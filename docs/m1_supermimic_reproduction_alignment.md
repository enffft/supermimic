# CoMotive M1 World Model 与 BPTT 复现对齐

当前训练入口采用纯 PD 与简化参考跟踪奖励。执行资产兼容、编译偏差修复、后续验证及最新命令见[纯 PD 与训练加速报告](m1_supermimic_pd_reward_acceleration.md)。下文记录此前含前馈补偿的对齐实验。

M1 新入口在 RTX 4070 SUPER 12 GB 上完成 2,048 环境、全量 800 个训练布局和旧 Controller RSI 池的两轮连续联合更新。每轮使用 WM 2048×H8、Actor 4096×H32 和 Critic 5×4。实测 eager CUDA 分配峰值 2,794 MiB。小批真实数据上，WM 与 Actor 分批梯度相对 L2 误差分别约 8.14×10⁻⁸ 与 8.49×10⁻⁷。只进行了限步正确性测试及压力测量。现有短测 WM 的动作响应幅值还远小于 MuJoCo，参考运动跟踪能力留待后续验证。

## Go2W 对齐依据

从本机参考仓库用 Git 读取 `experiment/go2w-reference-reproduction` 的 `0bde0c1ce34f401300b8cc421ef6139167442c24`，核对配置、runner、梯度累积、加速、验收和诊断代码，以及 implementation alignment、comparative analysis、gradient accumulation validation、training acceleration、training report、long-run evaluation。核对固定上游 `uwvwko-zzz/go2w-supermimic` 的 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2` 中的 `core/{train,imagine,replay,world_model,terrain_world_model}.py`。成功配置实跑 60,000 轮，累计 122,880,000 真实转移、239,972 WM 更新、59,700 Actor 更新、1,194,000 Critic 更新和 7,824,998,400 想象转移。[Go2W 源码](https://github.com/uwvwko-zzz/go2w-supermimic/tree/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core) · [长程报告](https://github.com/enffft/supermimic/blob/0bde0c1ce34f401300b8cc421ef6139167442c24/docs/experiments/go2w_reference_reproduction/long_run_evaluation.md)

| 项目 | Go2W 成功实现 | M1 |
| --- | --- | --- |
| 采集 | MJLab/Warp，2048×1 | CPU MuJoCo，2048×1，支持等比例小采样块 |
| 状态 | 局部速度、重力、关节、物理上下文和地形 | 局部机身与全身关节、夹爪、当前球、接触与 CONNECT |
| WM | 残差 MLP 512×3，H8，2048/2048，每轮 4 次 | 同规模，速度增量与结构化积分 |
| Actor | 4096/1024，H32，每轮一次 Adam | 同批量与时间长度，现有 Command–Latent Teacher |
| Critic | 256/128/64，5×4，目标网络 τ=0.02 | 同层宽、更新频率与 τ，输入接入 M1 参考和任务条件 |
| 优化 | Adam，β=(0.9, 0.999)，先全局范数 1，再 Actor 元素 ±0.1 | 同设置，WM/Critic 2e-4，Actor 基础 6e-5 |
| 预热与调度 | 300 实采单位预热，1000 Actor 更新 ramp，hold 后余弦 | 相同计数，余弦预算由 `--actor-decay` 设置 |
| 精度 | FP32 | FP32，关闭 TF32 矩阵精度捷径 |
| Replay | 每环境 512 帧，地形事件优先采样和归档 | 每环境 512 帧，均匀窗口与既有失败回溯 RSI |

Go2W 地形优先采样使用滑移、触地变化等地形事件作窗口排序，并含独立归档池。M1 使用现有训练布局、旧 Controller RSI 和失败频率回溯分布采集，在连续 Replay 上均匀采样。新入口按 30% 出生、30% 均匀 RSI、40% 困难 RSI 使用种子快照。未指定快照时退回出生。优化循环每累计 2048 条真实转移结算一次，包括 4 次 WM、预热后 1 次 Actor、20 次 Critic 和 1 次 EMA。余数跨物理采集块累计。WM 在收到第 8 个连续物理帧后开始，Actor 起点需要同一回合内完整十帧。从第 301 个单位开始 Actor ramp，第 1000 次更新达到基础 LR。余弦默认关闭，等长训预算确定后可按 Actor 更新次数配置。`training.jsonl` 同时记录名义与有效转移、优化器实际更新及计时。

## 物理状态、动作和输出

Replay 中 MuJoCo packed state 保留 79 个值，根位姿与 twist 位于前 13，四元数为 wxyz，角速度从 MuJoCo body 系转换到 world。后续为 24 关节位置、24 关节速度、TCP 世界位置、当前球世界位置与线速度、双指接触、TCP 四元数和 TCP 位移差分速度。四个轮角沿用零占位。两个夹爪传感通道按物理平均值建立对称模型，同时保留真实 Replay 读数。active ball 由当前任务编号查 ball order，出球时刻依旧记录离开目标的物理结果。篮球半径、质量和平地高度由同一 MotionBank 场景合同校验，固定属性无需作为动态预测通道。

| 送入 WM 的字段 | 维度 | 坐标和单位 | 自回归来源 |
| --- | ---: | --- | --- |
| 相对地面高度 | 1 | m | 世界位姿积分 |
| 投影重力 | 3 | body，无量纲 | 由积分四元数解析转换 |
| 机身线速度、角速度 | 6 | body，m/s、rad/s | 世界速度经当前体坐标转换 |
| 腿、臂、平均夹爪位置 | 19 | rad、rad、m | 积分后按执行器合同重排 |
| 腿、轮、臂、平均夹爪速度 | 23 | rad/s 或 m/s | 残差速度预测 |
| 当前球相对基座位置、线速度 | 6 | body，m、m/s | 自由球积分或已生效 CONNECT 运动学 |
| 双指、轮地、篮底支持、机篮碰撞 | 8 | 真实布尔标签、递归概率 | 独立事件 logits，逐分组 BCE |
| 当前与上一 Motor23 | 46 | Replay 目标为 rad、rad/s、m，模型为标定坐标 | 训练回放实际执行值，想象中执行当前 Actor |
| CONNECT 生效状态 | 1 | 布尔 | 实采使用动作作用期间约束，想象调用原释放及抓后协议 |

总输入 113D。66D 局部状态由实际或预测物理状态构造，绝对 XY/Yaw 只在世界位姿、任务条件和奖励中维护。球体、接触、CONNECT 为仿真特权，Actor 仅接收既有 780D History、4D Task、6D Command 与 10×56D Reference 所得 64D Latent。WM 网络输出 32 个速度增量与 8 个事件 logits，位移使用同一控制间隔两端的速度积分。姿态用 body 旋转向量积分，四元数正负等价。TCP 位姿和速度来自 `TcpKinematics`，包含基座线速度、角速度作用以及各臂关节对工具的贡献。

WM 状态和速度残差各使用独立的 Welford 统计。物理初值来自出生关节中心、0.35 m 机身高度、标定夹爪中点及现有速度尺度。状态标准差 floor 为对应名义尺度的 1/4，残差名义尺度为速度尺度的 1/4，其 floor 为名义残差的 1/4。统计仅纳入刚采到的真实转移，H8 与 H32 内保持固定。Actor 归一化合同沿用原路径。Motor23 的标定复用 `center + scale * motor`，Replay 在 CPU 存 SI，采样边界一次映射回相同模型坐标。WM 动作、Actor 端实际执行及评估使用相同的 `compose_motion`，补偿限幅和伺服边界仍由执行合同处理。Frozen Dynamics 通过 predicted proprioception 接收输入梯度，优化器仅持有 Actor 参数。

## 学习递推与奖励兼容性

- **H8。** 每个窗口仅用真实首帧，随后每步递归使用上一步预测与下一条实采 Motor23。真实终止、管理超时、换球和环形覆盖均不可穿透。有效前缀包含产生边界的那一步，保留该步的接触和碰撞标签。全批物理分母和接触分母在切微批前计算。速度残差损失及位置、姿态、事件损失有各自尺度和分组，日志另存逐组 SI RMSE。
- **H32。** 从环形记录重建十帧真实预控制观测，包含每帧的上一 Motor23。窗口可以跨同回合真实换球。每个想象步重新构建参考索引、4D Task、6D Command，并将预测观测和本步已执行的 Motor23 推入历史。完整图保留到第 32 步，每个微批独立反传，所有微批梯度累加完毕统一裁剪并执行一次 Adam。有效批 4096，微批 1024，WM 有效批 2048，可独立调小其微批。
- **Actor 与 Critic。** Actor 最小化负的折扣奖励和一次末端 bootstrap，按 batch 平均。现有 M1 奖励是每控制步的数值，额外乘 `DT` 或除以 horizon 会改变奖励尺度。Target Critic 的输入含归一化物理状态、上一动作、任务、指令、当前参考特征与 CONNECT。Actor bootstrap 的显式上一动作输入 detached，状态及条件路径可微。Critic 用同一冻结 target 计算逐步 TD(λ)，目标和输入 detached。终止后的状态从 Critic loss 中去权，存活未终止状态由累计生存概率加权。更新五轮、每轮四批，再执行一次 Polyak。
- **名义预算。** 一个完整联合周期 2048 真实转移，65536 WM 预测转移，131072 想象转移。名义比 32 和 64。测量时同时记载有效前缀数、实际存活步数和预热后的统计口径。记录不会把微批数或 Critic epoch 计成 Actor 更新。

真实和想象使用同一 TrackingReward 公式与参数，包括底盘、姿态、关节、轮速、TCP、滑移、三项速度奖励、接近、抓取、抬升、搬运、放置、动作正则、掉球与跌倒。连续跟踪、球间距、接触条件成立时的抬升、搬运进度等可向物理状态反传。双指接触、篮底支撑与机篮碰撞用预测概率经布尔判定接入原物理事件代码。稳定抬升、换球、释放、合法放置和离散奖励延续既有判据，事件比较本身无梯度。只有真实起点的已有 CONNECT 或想象中满足原协议的合法抓取，才可激活持球约束。约束内保留原锚点相对变换，求解器柔性和接触摩擦仍需模型学习。

真实跌倒和任务终止使用原高度、倾角、抓取等待、掉球及成功条件。想象附带几何软生存权重，离散终止后续回报和 bootstrap 归零。换球时停止当前 active-ball 想象的回报，真实物理链照常继续下一目标。单活动物体模型无法判断之前所有球是否仍在篮内，因此想象最终成功只使用末球的局部条件。管理时间上限在真实 Replay 划分回合，想象使用自己的 BPTT horizon。根高度和倾角软生存宽度分别为 .015 m 和 .025 无量纲倾斜误差，仅作用于目标的生存乘子。现有真实奖励与物理终止未引入新的条件。

## 验证

### 状态时序与动作响应

对旧 Controller 16 个真实快照施加固定动作带，覆盖接近、转向、抓取、抬升、运输、对齐、投放、退避，含 6 个已 CONNECT 起点。两路均从同一 MuJoCo 状态和约束恢复，每组只扰动首步，后续动作带相同。幅度分别为腿 0.003 rad、轮 0.15 rad/s、臂 0.003 rad、夹爪 0.0003 m。原带恢复的 packed state 最大差为 0，执行器 SI 动作误差 3.73×10⁻⁹。TCP 位置对拍最大绝对误差 3.41×10⁻⁷ m，TCP 速度相对 MuJoCo Jacobian 最大误差 1.95×10⁻⁷ m/s，相对实采区间差分最大差 0.0201 m/s。全局 XY 平移、旋转与 quaternion 取反后，局部输入最大差 8.34×10⁻⁷。32 步动作带上，底盘位移用梯形积分的 RMSE 为 2.69×10⁻⁵ m，半隐式为 5.85×10⁻⁵ m。腿臂关节的误差分别约 8.11×10⁻⁴ 和 8.17×10⁻⁴ rad。

| H1 同组速度响应 | WM/真实幅值中位数 |
| --- | ---: |
| 腿 | 0.0620% |
| 轮 | 0.1284% |
| 臂 | 0.0135% |
| 夹爪 | 0.0951% |

该 WM 只有 16 次模型更新。H4/H8/H16/H32 响应的方向与幅度，及底盘速度、TCP、夹爪的变化都已记录。长时域轮速幅比可超过 1，方向仍不稳，机械臂幅比仍低。当前能验证的是对拍接口和动作梯度连通，尚不能确认学习后的模型已重现真实物理雅可比。[响应及可重放证据](results/m1_supermimic_reproduction/validation.json)

### 梯度、优化器和恢复

固定真实 Replay 测了 WM 23 条 H8 窗口的整批与 7/7/7/2 微批，以及 Actor 11 条 H32 起点的整批与 4/4/3 微批。CPU FP32 实测如下。测试覆盖从末步奖励及末端 bootstrap 回到首步 Motor23、Encoder 与 Decoder 梯度，以及 WM、Dynamics 和 Target Critic 冻结关系。合成边界测试覆盖有效长度不等、尾批、零事件标签和缺失行填入 NaN。

| 指标 | WM | Actor |
| --- | ---: | ---: |
| 裁剪后梯度相对 L2 | 8.14×10⁻⁸ | 8.49×10⁻⁷ |
| 裁剪后梯度余弦 | >0.9999999999 | >0.9999999999 |
| Adam 参数步长相对 L2 | 4.07×10⁻⁶ | 2.25×10⁻⁵ |
| Adam 一阶矩相对 L2 | 5.86×10⁻⁸ | 8.53×10⁻⁷ |
| Adam 二阶矩相对 L2 | 1.95×10⁻⁷ | 1.54×10⁻⁶ |
| Adam step 差 | 0 | 0 |
| Critic detached TD(λ) 目标相对 L2 | — | 2.09×10⁻⁷ |

CUDA 小规模运行从 2048 步的 checkpoint 恢复到 4096 步，累计 WM/Actor/Critic/Target 优化更新分别达到 8/2/40/2。恢复保存训练配置及参考身份、Actor、WM、在线与 Target Critic、三个 Adam、真实归一化统计、学习率时钟、Replay、探索噪声、RNG、RSI 索引和采样统计、MuJoCo 物理状态与任务信息。MuJoCo 后端的求解器内部 warm start 和进程缓存未序列化，跨进程续跑不能承诺逐位复现。保留最近三个完整检查点，`latest` 和 `final` 可指向同一完整目录，`best` 保存开发集最佳成对权重。Teacher/Dynamics 导出通过原评估入口的配对校验，并完成 100 个保留布局各 5 步装载冒烟。旧 PPO 与其它回归共 91 项通过，其中依赖 MJLab 的 14 项奖励审计在 `supermimic` 环境通过。

### 全尺寸性能

CPU MuJoCo 采集，GPU RTX 4070 SUPER FP32。800 布局和 87,740 个历史 RSI 快照复用已有档案。两个实际联合周期之前共 9 个填充/短测试预热单位，实采总数 22,528。完整测试累计 16 次 WM、2 次 Actor、40 次 Critic、2 次 Target，分别产生 262,144 WM 预测和 262,144 Actor 想象转移。有效数分别为 260,003 和 183,289。这里的预热仅用于压力测量，默认正式入口仍为 300。

| 指标 | 两个完整 eager 周期实测 |
| --- | ---: |
| 每 2048 个真实控制步，含采集和 stats 传输 | 0.136–0.143 s |
| MuJoCo 物理与任务推进 | 0.059–0.063 s |
| 单次 WM 学习 | 0.214–0.295 s |
| Actor H32 imagination forward | 1.88–2.27 s |
| Actor BPTT backward | 3.10–3.23 s |
| 单次 Actor 学习 | 5.07–5.60 s |
| Critic 20 次更新及 Target EMA | 0.042–0.050 s |
| Actor Replay 读取及历史重建 | 0.021 s |
| Actor 批次 CPU→CUDA | 0.002–0.003 s |
| 综合周期 | 6.26–6.70 s |
| Actor 更新/分钟 | 9.0–9.6 |
| 综合想象转移/秒 | 19.6k–20.9k |
| 综合真实转移/秒 | 306–327 |
| CUDA 分配 / 保留峰值 | 2794 / 3324 MiB |
| 主机 RSS 峰值 | 6877 MiB |
| Replay 容量（512×2048） | 944 MiB |

持续吞吐主要受 Actor 图的多次小算子派发与完整反传影响。按实测周期计算的 M1 eager 学习率约为 Go2W 已报告长训真实吞吐 4201.5 步/秒的 7%–8%。两套后端和奖励的计算构成不同。显存和短周期验收已通过，接触建模及真实闭环能力仍待长程验证。[逐周期数据含 GPU 利用率抽样](results/m1_supermimic_reproduction/validation.json)

从同一全尺寸 checkpoint 分别续跑两轮，Inductor 只编译单步 imagination，WM 与 TD(λ) 保持 eager。首轮冷编译及学习耗时 194.6 s。次轮联合周期 1.70 s，Actor forward/backward 为 0.230/0.218 s，折算约 35.2 次 Actor 更新/分钟和 76.9k 想象转移/秒。匹配的 eager 次轮用时 6.27 s，编译候选实测加速约 3.68 倍。编译路径达到完整批量与显存要求，但首轮同配置的平均过程回报从 8.700 变为 9.102，预裁剪梯度范数从 1.225 变为 1.289，131,072 条想象转移中有效计数相差 34，真实 WM 有效计数相同。H32 经过连续物理预测和硬事件比较，细小状态差异可能放大，具体偏差来源仍需逐步对拍。当前训练命令默认使用已验证的 eager 路径，`--compile` 留作显式诊断选项。[同起点两轮性能及数值对照](results/m1_supermimic_reproduction/validation.json)

## 训练准备命令

等训练时长获批后设置 `M1_BUDGET_MINUTES`。现有完整 RSI 池已就绪，无需重复采集。以下命令沿用默认 FP32 eager。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
logs=logs/m1_multiball
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
dynamics="$logs/learned_dynamics.c0ZwdiEw/fit/frame/best.pt"
clean="$logs/student_bc.VE5O70DU/demos"
snapshots="$logs/alternating_formal.xxI3R155/seed"
run=$(mktemp -d "$logs/supermimic_tracking.XXXXXXXX")
base=(--controller "$controller" --dynamics "$dynamics" --clean "$clean" --snapshots "$snapshots")
train=( "${base[@]}" --envs 2048 --steps-per-env 1 --wm-micro 2048 --actor-micro 1024
        --max-minutes "${M1_BUDGET_MINUTES:?set the approved training budget}" )
python -u scripts/m1_supermimic_training.py train "${train[@]}" --output "$run/train"
```

`--max-minutes` 从准备就绪开始累计训练、评估和保存时间，完成当前采集块及对应更新后退出。训练继续时用新的输出目录。可增加累计时间或累计采集块上限。

```bash
python -u scripts/m1_supermimic_training.py train "${train[@]}" \
  --resume "$run/train/latest" --output "$run/continued"

tail -F "$run/train/training.jsonl" | jq -c '{
  iteration, counts, collect_s, cycle_s, wm_valid_fraction, actor_valid_fraction,
  wm_predicted_per_real, imagined_per_real, actor, critic, dev_score
}'
```

训练中以训练外开发集定期完整出生评估。结束后使用 `best` 或 `final` 的成对权重。以下为 `final` 的独立保留集和 WM 诊断命令。

```bash
paired="$run/train/final"
python -u scripts/m1_command_latent.py evaluate --controller "$controller" \
  --weights "$paired/teacher.pt" --dynamics "$paired/dynamics.pt" \
  --demo-test "$clean" --output "$run/held_out"
python -u scripts/m1_supermimic_training.py diagnose "${base[@]}" \
  --checkpoint "$paired" --per-count 2 --probes 16 --output "$run/wm_diagnostics"
```

全尺寸正确性测试可按下列限步命令复验。报告中的续跑对照从同一 `pressure/latest` 开始，分别保存到独立目录。

```bash
probe=$(mktemp -d /tmp/m1-supermimic.XXXXXXXX)
python -u scripts/m1_supermimic_training.py train "${base[@]}" --iterations 11 \
  --warmup 9 --max-minutes 5 --eval-every-steps 0 --output "$probe/pressure"
```

完整字段、固定批比较和各动作组的对拍数据均在随附文件中。奖励简化、增强实际动作响应以及训练时长将在下一轮讨论。[验证数据](results/m1_supermimic_reproduction/validation.json)
