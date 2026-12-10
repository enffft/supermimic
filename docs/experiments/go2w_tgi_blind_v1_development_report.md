# Go2W Terrain-Grounded Blind Locomotion V1

V1 使用 SuperMimic 从零训练统一的 Go2W Actor。Actor 输入为五帧本体感知和三个速度命令，共 253 维。实现已通过静态检查和轻量 CPU 单元测试。策略能力、Warp 运行时及资源占用待实际验证。

## 基础与参考

| 项目 | 版本与用途 |
|---|---|
| 开发分支 | `experiment/go2w-tgi-blind-v1` |
| 基础 | 本地 `experiment/go2w-motion-prior` 的 `90c6db87450c4e1a6e5a01dbbdd3006c045118b5` |
| UniLab / UniSim | Conda 环境 `go2_unilab`，UniLab 1.5.9 的本地源码位于 `794c0bbd67771ac48407e084c0164c0e841bfd97`，UniSim 2.7.1，MuJoCo 和 MuJoCo Warp 均为 3.11.0 |
| TGI | [论文](https://arxiv.org/abs/2611.41771) · [源码 7dc5dbe007f109e70dd404fcd83120882ac3813d](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/7dc5dbe007f109e70dd404fcd83120882ac3813d) |
| go2w-supermimic | [源码 9d15569a8e7d688eda27b3ed2ae14315ea90bbd2](https://github.com/uwvwko-zzz/go2w-supermimic/tree/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2) |
| MUJICA | [论文](https://arxiv.org/abs/2605.13058) · [项目页](https://hyzenthlayer.github.io/mujica/)。本轮引用论文和项目公开材料中的轮腿协调与联合速度跟踪思路。项目页未提供 MUJICA 实现的可核验提交。 |
| Go2W 机器人资产 | [Unitree MuJoCo 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d)，本仓库保留已审计的逻辑关节顺序、轮坐标、网格与 gear=1 电机。 |

开发使用独立 worktree。原目录存在未提交修改，基础分支相对 `user/experiment/go2w-motion-prior` 的本地跟踪引用落后一个提交。V1 以明确的本地基础提交开发，原工作区的未提交修改及远端后续提交均未纳入。

TGI 的 `mdp/heightmap.py` 先从静态网格生成高度图，再做双线性采样。`training/trainer.py` 在每个预测位姿更新地形上下文，并使用预测接触和地形支撑质量，可在预计不可靠的落脚处用 Critic 值截断 Actor 回传。其 `ImpulseWorldModel` 将腿式足底力用于动力学，本轮保留现有 Go2W 结构化积分，将接触与力作为辅助预测，BPTT 保持连续。

Go2W 参考实现中，V7 是 V5 加非轮碰撞终止。V6 的 `wheel_obstacle_clearance` 只在 revision 6 注册。V7 已有的 `unnecessary_wheel_lift` 使用机身下方地面，V1 的抬升成本使用本仓库轮网格包络对应的局部地面。参考 Actor 历史有可选轮速，V1 保留四轮可测轮速。参考地形扫描是 21×13、覆盖 ±1 m 和 ±0.6 m，V1 使用本仓库较窄的前向偏置窗口。参考碰撞阈值为 10 N 并读取控制周期内的历史，V1 用 10 N 和 60 N 区分轻触与严重事件，标签读取最后求解子步。参考 WM 将接触与 asinh 力损失各乘 0.1，V1 保留这两个初始权重，增加 0.1 的独立碰撞损失。

## 原系统数据流与问题

1. Go2W 混合控制器接收 16 维归一化动作。12 维按关节范围映射为腿目标，4 维按 15 rad/s 映射为轮速目标。四个 5 ms 子步各自从物理状态计算饱和 PD 力矩。
2. 真实采集由 pre-action 状态和 reward phase 的 post-action 状态组成。Replay 记录裁剪后实际执行的动作、上一动作、命令、地形元数据、终止和 reset 边界。Actor 以 50D×5 的 term-major 历史加 7D 直连 goal 得到 257D，额外 4D 表示地形类别。
3. WM 使用世界位置、四元数、世界线角速度、12 腿关节位置及 16 关节速度。41D 序列化状态对应 40D 动力学输出。原地形输入是 11×7 扫描，x 从 −0.42 到 +0.78 m，y 从 −0.36 到 +0.36 m，间距 0.12 m。扫描是 yaw 对齐的基座相对高度。现有 WM、Reward、Critic 已支持逐预测位姿查询，原楼梯表面来自与碰撞盒对应的解析分段。
4. 旧版归一化和训练窗口已区分当前状态与下一状态。Actor 使用可微的 reward 和几何软终止，Critic 使用想象轨迹生成 TD(λ) 目标。旧版采集为 0.02 的独立高斯噪声。原终止与碰撞之间没有独立的基于真实接触的标签。
5. 十小时训练的先验、自主平地、地形阶段使用不同配额。左右侧移近期 Replay 样本均低于 0.10 m/s。第 7 小时 checkpoint 在重算后的低等级地形协议上通过 39/42，最终为 18/42。最终 WM 的第 8 步侧向响应方向余弦中位数为左 0.176、右 −0.170。旧实验表明单步响应与长时域响应需要分别验证。 [旧实验报告](../validation/go2w_motion_prior/long_run/training_report.md) · [解析配置](../validation/go2w_motion_prior/long_run/resolved_config.yaml) · [侧向诊断](../validation/go2w_motion_prior/long_run/lateral_world_model_diagnostics.json)

## 网络与 Actor 隔离

| 网络 | 旧 H8 宽度 | V1 H8/H16/H32 宽度 | 旧参数量 | V1 参数量 |
|---|---|---|---:|---:|
| Actor | 2048, 1024, 512, 256 | 256, 128, 64 | 3,286,800 | 107,216 |
| 结构化 WM 与辅助头 | 2048, 2048, 2048 | 512, 512, 512 | 8,763,432 | 731,706 |
| Critic | 256, 128 | 256, 128, 64 | 65,281 | 124,673 |
| 合计 | | | 12,115,513 | 963,595 |

参数量按实际 Linear、LayerNorm、bias 和三组辅助头推算，排除统计缓冲区和优化器。Critic 变宽的输入来自 281D 特权几何。WM 输入为 41D 不变量、16D 动作、281D 几何，输出仍由现有结构化积分器解释。头输出分别为 4 个接触 logits、12 个力分量及 2 个非轮碰撞 logits。

Actor 观测包含 12 腿位置偏差、12 腿速度、4 轮速度、3 机身角速度、3 投影重力及 16 上一实际动作。三个速度命令直连策略，使用固定量纲缩放。真值机身线速度、地形几何、地形域、接触标签、任务落点和 Critic 特征只用于训练侧。V1 使用独立 checkpoint schema `go2w_tgi_blind_v1`，评测严格校验 task contract 并严格加载权重。训练入口默认零初始化。

## 公用地形查询与物理标签

场景以同一份 MuJoCo 碰撞几何生成训练查询和仿真资产。底层地面按 MuJoCo 高程单元的三角面做分段线性查询。台阶与连续楼梯的立面来自垂直碰撞盒，查询按盒顶精确取高，台阶边缘的真实不连续保留。21×13 扫描延续原 11×7 的物理范围并加密到 0.06 m。轮特征为四轮局部间隙及跨胎宽高差，总计 8D。对照可将扫描设为 11×7 并关闭轮特征，得到 77D。足迹外部取各自局部地面，出图点具有无效掩码。

轮心 FK 来自本仓库腿链。轮碰撞网格轴向偏心约 50.8 mm、宽约 51.8 mm、半径约 86 mm。三条胎宽采样线结合轮轴在世界系的姿态计算最低点。这是滚动圆柱包络，20 cm 碰撞盒转角的实际接触仍由仿真决定。平坦坡面使用地形拟合平面法向，拟合残差在复杂边缘将目标向世界竖直方向收缩。原始 relief 默认开启，可用去平面残差做对照。

Imagination 对每个当前预测状态重新查询 WM 输入，终点状态用于 Reward、Critic 和几何终止。查询保留姿态和位置梯度，真实阶跃边缘的水平导数按分段定义。地形不会成为 WM 的预测状态。TGI 的 touchdown 回传截断未启用。

当前 UniSim Warp 适配器接受带静态 hfield 的 MJCF，直接接收 `SceneCfg.terrain` 会在构造时拒绝。V1 先通过 UniSim 的 MuJoCo 场景物化器生成固定的 MJCF 与出生元数据，两后端读取同一场景。训练课程由 Go2W 命令项管理。MuJoCo Warp 的 named sensor view 可驻留设备上，运行时传输和原生传感器开销需要测量。

接触传感器在 `world` 与各轮碰撞 geom 间聚合净力，为 4×3 世界系牛顿。旋转到机身系后训练 `asinh(F/100 N)`，反变换为 `100 N × sinh(output)`。非轮监测覆盖所有机身、髋、大腿和小腿碰撞 geom，在每个 geom 上取最后求解子步的最大接触力范数，再取全身峰值。轮接触阈值为 2 N。轻触为 10–60 N，严重为至少 60 N。严重碰撞终止，轻触按概率或真实标记计成本。读数无效时屏蔽辅助损失。终止 transition 仍可作为真实 pre-reset 末端标签，窗口后续状态不会来自新 episode。想象使用几何跌倒概率与严重碰撞概率的较大值，防止同一碰撞并发跌倒时双计，轻触成本排除严重事件。

## Reward

控制周期为 0.02 s。大多数项先得到每秒速率，在共用实现中乘一次 dt。环境 `scale_rewards_by_dt=false`。真实楼梯成功为一次性 +2，在速率接口中先除以 dt。Imagination 使用同一位置进展上的有界成功增量近似，真实成功由接触、几何和稳定性判据给出。终止通过 continuation 和 bootstrap 生效，附加终止奖励为零。

| 项 | 此前长训 | V1 候选与尺度 |
|---|---|---|
| 线速度 | vx、vy 各 3.0，分别使用 0.25、0.20 高斯及逐轴零速基线 | 机身系 XY 联合高斯 6.0 × exp(−‖eXY‖²/0.25²)，峰值 +0.12/步。旧基线关闭，保留平滑速度误差成本。 |
| 偏航 | 2.5，sigma 0.35 | 独立 2.5，sigma 0.35，峰值 +0.05/步。零速有现有站立项。 |
| Rolling Gate | 固定地形类别缩放和轮速一致性启发项 | 地形门控在 relief 0.02–0.06 m 连续释放，与 exp(−(vy/0.25)²−wz²) 相乘。 |
| 腿姿态 | 长训关闭 | 平地直行最大权重 0.030，复杂地形和非直行降至 0.002。hip/thigh/calf 分别乘 1/0.6/0.5。 |
| 腿运动 | 无对应门控项 | −0.12 × gate × 平均腿速平方。3 rad/s 时全门控约 −0.0216/步。 |
| 轮足抬升 | 无轮附近几何 | −0.20 × gate × 四轮超出 5 mm 的间隙平方和，按 50 mm 归一。单轮超容差 50 mm 约 −0.004/步。 |
| 障碍推进 | 全局楼梯 potential + 成功增量 | 局部 relief 门控与命令方向真实机身速度，前后有符号，最大绝对值 0.01/步。旧楼梯 potential 权重置零，越障成功奖励保留。 |
| 竖直速度与姿态 | 地形类别缩放，楼梯禁用拟合法向贡献 | 竖直速度平方系数 −0.50 至 −0.08。支持面拟合在阶跃附近退向竖直。 |
| 非轮碰撞 | 无真实分级 | 轻触最高 −0.004/步，严重事件结束轨迹。 |
| 基础项 | 动作平滑、关节限位、力矩、机身高度、横滚俯仰角速度与站立 | 保留，真实和想象用相同饱和 PD 端点代理参与力矩奖励，测量力矩独立记录。 |

新增速率项的权重独立可调。Rolling Gate 和 relief 表示可切换。强制关闭具体辅助头可把其 loss 权重设为零，真实碰撞与越障判据仍由传感器提供。

## 课程、探索与 Replay

- 八个固定环境配额依次为平地、粗糙、上坡、下坡、单级上台阶、单级下台阶、连续上楼、连续下楼，占比 20/10/5/5/15/10/25/10%。从零同时训练。默认 3% 环境保留跨等级覆盖，常规地形从 Level 0 开始。
- 六级高度为 2、4、8、12、16、20 cm。单级为一阶，连续楼梯为四阶，踏面 30 cm。前端为出生平台，最后一级之后有落地区。楼梯方向固定为世界 +X，速度 0.20–0.60 m/s，80% 纯前向，20% 有少量侧向和偏航。起始命令覆盖整个地形 episode，平地 10 秒，其余地形最长 35 秒。
- 非零平地及粗糙地命令比例为前后 40%、左右 20%、正反转 20%、耦合 20%，另有 8% 站立。符号随机平衡。初始 vx 调整为 [−0.30, 0.75] m/s，使最终 [−0.35, 0.75] 的晋级范围单调。vy 从 ±0.20 扩至 ±0.35 m/s，yaw 保持 ±0.80 rad/s。20% 使用目标范围。平地速度独立维护每个带符号技能等级。
- 台阶晋级依赖真实成功。所有轮越过末级、机身位于落地区且高度正确、至少三轮接触、保持 10 控制步、无跌倒或严重碰撞，同时限制侧向偏移。斜坡晋级还检查走完整段坡面、行进通道及接触支持。粗糙地晋级检查跟踪和接触支持。地形日志按类型与等级计数尝试、成功、跌倒、卡住、超时、非法碰撞和升降级。
- OU 每环境独立保存状态，reset 清零，默认 ρ=0.95，腿和轮的归一化幅值均为 0.15。对轮的未裁剪平稳标准差为 2.25 rad/s。腿目标扰动取决于默认角与两端限位距离，日志直接用实际关节目标差计 rad。评测通过 Actor 输出执行，探索关闭。
- 默认 WM 采样比例是近期均匀 50%、近期接触事件 25%、历史成功 12.5%、历史罕见接触 12.5%。历史复用有界 CPU 窗口池，历史成功归档包含真实成功终点和该集较早的有效推进片段。当前困难事件包括离地落地、冲击、竖直运动和非轮接触。历史罕见池要求有效推进或严重碰撞。空池回退到近期均匀采样，窗口遵守真实 reset 边界。Actor 有独立的历史起点比例，默认 5%，历史空时使用近期真实起点。
- `tgi_metrics.jsonl` 按训练间隔写出跟踪 RMSE、速度/动作/OU 实测、奖励原值和加权每步值、辅助头质量、动力学单步及多步误差、课程统计与各 Replay 池采样覆盖。`train_log.csv` 保留通用 Actor/Critic loss、梯度范数、存活权重及吞吐。WM 训练窗口为 H8，额外的 H16/H32 误差来自留出诊断。

## 已执行检查与待验证

- Python/Ruff 检查和 `git diff --check`。
- 44 项轻量 CPU 测试通过，其中 18 项 V1 测试。覆盖静态楼梯与反向几何、扫描坐标与梯度、纯盲踏观测、奖励单调性和符号、接触标签与原生接触力方向、三档 H 的小网络 WM/Actor/Critic backward、掩码/history 回退、课程覆盖和真实越障晋级。其余 26 项为相关旧任务的张量、配置与 learner 回归。PyTorch 依赖报告 TorchScript 弃用警告。
- 三种 Hydra horizon 覆盖均解析为指定 H、WM window 8、后端 mjwarp。静态 MJCF 编译生成 6×8 出生阵列、1360×1040 的高度场、84 个 geom、40 个传感器。48 个出生足迹的四角高度跨度最大为 0 m。检查以单线程 CPU 和低调度优先级完成。
- 尚需实测 Warp 与 CPU MuJoCo 的传感器、PD 子步、碰撞标签、地形边缘和 reset 路径一致性。严重碰撞 60 N 是候选阈值。最后子步快照可能遗漏周期内的短撞击。
- 尚需验证多步动作响应、Actor/Critic 梯度、21×13 地形查询开销及显存、20 cm 上下台阶和连续楼梯、35 秒越障完成率、固定评测上的长期技能保持。未运行 GPU smoke test、训练、评测或性能测试。
- `paired_action_response` 接口位于 `tgi_logging.py`。给定相同真实起点的上下动作扰动序列、真实末端状态与共同有效掩码，输出 H1/H8/H16/H32 的 RMSE、方向余弦、幅值比及可比较样本数。比对左右两侧和跃阶前后的片段，排除已发生 reset 的分支。提高 horizon 前应同时检查符号、幅值、Actor gradient norm 和存活概率，沿用 H8 作为第一轮基线。

## 后续命令

以下为用户后续执行的命令。安装的 Conda 环境路径指向旧仓库的 editable 包，所以需要显式优先加载分支内的源码。

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-tgi-blind-v1
source /home/yifeiy/miniconda3/etc/profile.d/conda.sh
conda activate go2_unilab
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

### A. 128 环境 smoke

```bash
for h in 8 16 32; do
  python -m tools.train_go2w_tgi_blind_v1 \
    --output "logs/tgi_blind_v1/smoke-h${h}" \
    algo.horizon="$h" algo.num_envs=128 algo.iterations=6 \
    algo.wm_only_iters=1 algo.wm_batches=2 algo.wm_batch=32 \
    algo.pi_batch=32 algo.warmup_steps=16 algo.log_every=1 || break
done
```

查看 `train_log.csv` 中 WM、Actor、Critic loss 和梯度，核对 `tgi_metrics.jsonl` 的命令配额、传感器与 Replay 有效性。开始长训之前先在此处验证 GPU 端完整数据流。

### B. 资源与速度

```bash
for n in 1024 2048 4096; do
  python -m tools.train_go2w_tgi_blind_v1 \
    --output "logs/tgi_blind_v1/bench-${n}-h8" \
    algo.num_envs="$n" algo.horizon=8 algo.iterations=100 \
    algo.wm_only_iters=10 algo.wm_batch=512 algo.pi_batch=256 \
    algo.log_every=10 algo.profile=true || break
done
```

`summary.json` 包含有效训练吞吐、PyTorch 峰值已分配和保留显存、分段耗时。Warp 的分配和接触求解包含在整机进程显存和仿真分段耗时中，从另一个终端按间隔记录 `nvidia-smi`。对比 profiler 和常规模式时考虑同步成本。4096 环境与 H32 的容量尚未验证。需要做扫描对照时加上 `env.commands.velocity.grounding.scan_resolution=[11,7]` 和 `env.commands.velocity.grounding.wheel_local_features=false`，并使用新的输出目录。

### C. 90 分钟短训

```bash
python -m tools.train_go2w_tgi_blind_v1 \
  --output logs/tgi_blind_v1/short-h8 --seconds 5400 --eval-every 1800 \
  algo.num_envs=1024 algo.horizon=8 algo.wm_batch=512 algo.pi_batch=256
```

检查纯侧移方向和目标幅值覆盖、站立与前后速度误差、Level 0–2 越障、接触力误差和 Rolling Gate。间隔评测使用冻结 Actor 和独立 MuJoCo 固定案例。

### D. 约十小时长训

```bash
python -m tools.train_go2w_tgi_blind_v1 \
  --output logs/tgi_blind_v1/long-h8 --seconds 36000 --eval-every 1800 \
  algo.num_envs=1024 algo.horizon=8 algo.wm_batch=512 algo.pi_batch=256
```

按前面的验证结果替换环境数、H 和 imagination batch。预算按有效训练时间计，固定评测另占墙钟时间。`last.pt` 保存最近完整 checkpoint，`latest_actor.pt` 保存最近 Actor，`best.pt` 保存固定评测综合评分最高的 Actor。综合评分平地占一半，七种地形的平均成功率占一半。

### E. Actor-only 固定评测

```bash
for ckpt in best latest_actor; do
  python -m tools.evaluate_go2w_tgi_blind_v1 \
    --checkpoint "logs/tgi_blind_v1/long-h8/${ckpt}.pt" \
    --output "logs/tgi_blind_v1/long-h8/${ckpt}-fixed.json" \
    --seeds 2026 2027 2028 --batch-size 16 || break
done
```

覆盖平地固定速度、左右镜像、命令切换、粗糙地、上下坡、单级上下台阶、连续上下楼及 20 cm 等级。每个平地命令按该相位的三轴 RMSE 和有向速度验收。地形评测包含实际接触、碰撞和越障完成标志。

## 文件与主机保护

| 范围 | 变更 |
|---|---|
| SuperMimic | `learner.py`、`networks.py`、`replay.py` 接入可选地形特征、辅助头、真实事件采样和独立 Actor 起点。 |
| Go2W 通用接线 | `config.py`、`curriculum.py`、`env.py`、`manager_terms.py`、`mdp.py`、`registry.py`、`terrain.py`、`traversal.py`。旧配置继续保留。 |
| V1 逻辑 | `tgi.py`、`tgi_atlas.py`、`tgi_contacts.py`、`tgi_curriculum.py`、`tgi_logging.py`。 |
| 配置、命令和测试 | `go2w_tgi_blind_v1.yaml`、`tools/train_go2w_tgi_blind_v1.py`、`tools/evaluate_go2w_tgi_blind_v1.py`、`tests/tasks/test_go2w_tgi_blind_v1.py`。 |

现有训练进程及其源代码、配置、模型、日志和 Replay 保持原状态。没有安装依赖或改变 Python、PyTorch、CUDA、驱动和系统环境。GPU 操作仅为 `nvidia-smi` 只读查询。测试张量限于单元测试，未产生训练数据。所有修改位于独立 worktree。
