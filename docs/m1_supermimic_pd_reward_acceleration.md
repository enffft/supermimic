# CoMotive M1 纯 PD、参考跟踪奖励与 SuperMimic 加速

## 对齐来源

只读核对了本机 Go2W 仓库的分支 `experiment/go2w-reference-reproduction` 和 HEAD `7b6f9b2`。采用有正式效果证据的 `blind_locomotion_20261214-020000_seed0` 作为速度和算法参考。该运行目录在 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/`，`resolved_config.json` 指向 `4e68f21ba275c4dd99d9330e7671e6b6e36f3c51`、上游 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。日志第 60,000 轮记录 122,880,000 条真实转移、59,700 次策略更新、29,247 s，约 4,201.5 步/s。对应权重固定测试 27/27。仓库还包含 V7 延续实验和后续精度优化实验。这里引用实际长训落盘配置，训练套件中的同名 V6/V7 参数文件可有不同预算。[Go2W 长训记录](https://github.com/enffft/supermimic/blob/0bde0c1ce34f401300b8cc421ef6139167442c24/docs/experiments/go2w_reference_reproduction/long_run_evaluation.md)

Go2W 使用 GPU Replay、MJLab/Warp queued、FP32 highest、固定形状全图 Inductor 单步 Actor 和 WM、编译 TD(λ) 和 Critic loss。物理 CUDA Graph 因本机驱动关闭。WM 和 Actor 每个微批完整反传后统一裁剪，Adam 使用默认 β 和 PyTorch 设备默认实现。其 Actor OU 在归一化动作输出加噪，ρ=.95、稳态 σ=.15，随后限幅。M1 采用相同的 OU 时序形式和重置方式，按实际关节执行单位校准探索。M1 迁移了固定形状单步编译和 TD(λ) 编译。H8 有效前缀分母、Actor norm→element 裁剪、20 次 Critic Adam 和一次 Target EMA 沿用原对齐。Critic 用时见性能表。CPU MuJoCo 继续使用 UniLab `mjbatch` 原生线程池。[参考训练实现](https://github.com/enffft/supermimic/tree/4e68f21ba275c4dd99d9330e7671e6b6e36f3c51/tools/go2w_reference) · [M1 CPU 迁移](M1_UNILAB_MIGRATION.md)

## 执行与资产

Teacher 的 10×56D Future Reference、10×78D History、4D Task、6D Command、64D latent 和全动作 23D 保持原合同。新路径为 Encoder/Decoder → SI Motion23 → `motion_to_motor23` → 标准伺服或 113D WM。Motor23 保留 12 腿部位置、4 轮速、6 臂部位置和 1 对称夹爪开度的原交错顺序，其中轮索引为 3、7、11、15。模型输入包括当前和上一 **实际** 执行动作。单步映射与历史零前馈路径逐项相等，真实 MuJoCo 带上 Motor23 重建最大差为 0，TCP 速度与 MuJoCo Jacobian 最大差 1.95×10⁻⁷ m/s。

实测 compiled MuJoCo XML 仍为 5 ms 物理步、每次控制做四个子步。腿部 Kp/Kd=250/9，机械臂 32/1。轮速和夹爪增益、偏置、控制区间和力限制从编译模型读取，随数值证据保存 24 个实际伺服通道的完整数组及所用模型身份。旧控制 fingerprint `12c25ec5…e1d1be` 继续匹配。训练、想象及评估直接调用同一 Motor23 映射。纯 PD 训练链的 Torch 图不含 Dynamics、Torque18 或 Exec41。

本体观测的独立 51D center/scale 从认证 Dynamics 文件 `5629e87c…e3578a` 一次性逐位提取。它们成为新 Teacher 的原有 obs buffers，checkpoint 还记录来源和纯 PD 合同。新入口只依赖 Controller 的场景及执行元数据，历史权重、B 表和历史 PPO 的评估入口继续可读。旧完整训练状态因控制语义和 Replay 不同会被拒绝。`--initialize` 允许明确选择合同兼容的旧 Teacher 参数，默认随机初始化。旧 RSI 快照以 Controller、物理控制身份及观测合同验证，保留包括历史前馈效果在内的真实上一 Motor23。快照池沿用 87,740 条种子数据，30/30/40 出生、均匀 RSI、困难 RSI，800 个训练布局及验证、保留集隔离。

## 奖励合同

真实和 imagined 调用 `ReferenceTrackingReward.evaluate`，真实外层只负责读取事件和写回 rim/collision 历史。下表的 (G(e^2,w,s)=w\exp(-e^2/s^2))。各分组 RMS 项用组内均方误差，机身线速度、基座位置和 TCP 用向量平方和。

| 原编号 | 奖励与公式 | 权重 / 尺度 | 激活 |
| --- | --- | --- | --- |
| R1 | (G(\Vert p-p^*\Vert^2,1,.35)) | 1.0 / .35 m | 有效参考 |
| R2 | (0.6\exp(-(1-(q\cdot q^*)^2)/.045)) | .6 / .045 | 有效参考 |
| R3 | (G(e^2,.2,.25)) 腿、臂分别计算，另 (G(e_{jaw}^2,.1,.008)) | .2/.2/.1，.25 rad/.25 rad/.008 m | 有效参考 |
| R4 | 两项 (G(e_{TCP}^2,.6,.30)+G(e_{TCP}^2,.6,.09)) | .6+.6 / .30/.09 m | 有效参考 |
| R5 | (G(\Vert v-v^*\Vert^2,.7,.30)) | .7 / .30 m/s | 有效参考 |
| R6 | (G(e_{wheel}^2,.35,3)) | .35 / 3 rad/s | 有效参考 |
| R8、R9 | (G(e_{\dot q}^2,.15,s)) | .15 / 腿 1.5、臂 1.2 rad/s | 有效参考 |
| R10 | (G(e_\omega^2,.1,.60)) | .1 / .60 rad/s | 有效参考 |
| R11 | (G(\Vert TCP-ball\Vert^2,.65,.30)) | .65 / .30 m | 仅抓取模式 0 |
| R13 | (4I_{grasp}) | +4 | 原合法抓取事件 |
| R19 | (15I_{legal\ placement}) | +15 | 既有释放、越篮沿、稳定篮底和无碰撞判定 |
| R20 | (-0.5\mathrm{mean}[c_i(v_{lat,i}/.15)^2]) | −.5 / .15 m/s | 原软触地高度/宽度均 .003 m |
| R21、R22 | (−2I_{basket\ collision}−7I_{fall}) | −2、−7 | 原碰撞、跌倒物理事件 |
| R24 | (−.25\mathrm{mean}[(a_t-a_{t-1})^2]) | −.25 | 归一化实际 Motor23 |
| R25 | (−15I_{drop}) | −15 | 原掉球终止，加法保留本步跟踪 |

四元数点积平方处理正负号等价，关节夹爪为两侧实际滑移平均。所有跟踪项在接近、持球和终止转移保持同一增益。R7 的轮心跟踪可由腿位置约束替代，删去参考轮心 FK。R12、R14、R15、R16、R17、R18 的抬升、持球、搬运、缺球、越沿和落框过程项移除，物理事件仍由原状态机记录。R23 幅值项移除，使纯 PD 可以输出有负载的偏置动作。连续跟踪、接近、侧滑与动作变化支持 BPTT。抓取、放置、碰撞和掉球共享实测/模型事件语义，事件布尔比较本身不可微。真实换球及等待机制保持原语义，单球 WM 在想象换球事件后停止累计回报。

固定状态的奖励逐项对拍最大误差为 0。真实奖励测试覆盖出生、实际运动和终止。旧 Controller 与扰动恢复的两组轨迹另进行离线逐项评分，参考时钟依据记录动作、事件和目标边界重建，篮底支持通过归档球体位置与速度近似。跌倒、掉球及放置加法由事件单测检查。初始纯 PD 随机策略的 raw OU 对照产生腿/臂 RMS 约 .339/.352 rad，J6 在两侧可用区间为 6.18/.10 rad，R20 最负约 −28.3。采用 SI OU (.045 rad, 1.35 rad/s, .045 rad, .0035 m) 的八场有限对比，腿/臂 RMS 约 .044/.045 rad，J6 RMS 约 .044 rad，平均侧滑惩罚从 −.901 降至 −.00343，跌倒从 8/8 降至 0/8。轮速探索 RMS 仍为 1.37 rad/s。样本内 raw tanh 饱和与 Motor23 触边均为 0，无法覆盖已学策略在夹爪边界的分布。

| 轨迹 | 旧奖励均值 | 新奖励均值 |
| --- | ---: | ---: |
| 旧 Controller 完整成功 | 7.683 | 4.613 |
| 扰动后完成 | 7.569 | 4.607 |
| 上轮 PPO 失败 checkpoint 的短回放 | 2.319 | 2.159 |
| 随机纯 PD，原 .15 logits OU | −.037 | .248 |

## 编译偏差定位

同一真实 Replay 固定输入的首步 Actor motor 最大差 1.20×10⁻⁷，WM 网络输出和 FK 之前的积分误差在 2.39×10⁻⁷ 内。首次显著偏差位于 TCP FK，完整 packed state 首步最大差 9.86。FK 单独复现时，改用函数式 gather 重排 MuJoCo qpos/qvel 仍有 5.29 的误差。真正的原因是 Dynamo 把 `int == mujoco.mjtJoint.mjJNT_HINGE` 的 pybind 枚举比较特化为错误的分支，省掉了关节旋转和速度贡献。统一用 Python 整数码比较后，在同一 64 行隔离复现中最大误差降至 2.15×10⁻⁶。单步差异早于硬事件，原错版在第 2 步已有碰撞历史分歧，在第 28 步出现参考帧分歧。回归测试用真实 MuJoCo 模型验证编译后的 hinge 位置和速度及梯度。

## 性能和验证

在同一个纯 PD checkpoint 上续跑四轮，全尺寸有效批和环境数保持一致。除第一轮为冷启动外，其余三轮取中位数。显存为 Torch CUDA 分配峰值，RSS 为进程高水位。旧含前馈 eager 的参考周期为 6.26–6.70 s。

| 路径 | Actor 微批 | 周期 s | 前向 / 反向 s | WM 单次 s | Critic s | CPU 采集 s | H2D s | CUDA MiB | RSS MiB | GPU 利用率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯 PD eager | 1024 | 5.99 | 1.77 / 2.96 | .230 | .045 | .157 | .009 | 2696 | 6750 | 53% |
| 纯 PD eager | 2048 | 4.62 | .91 / 1.45 | .241 | .047 | .153 | .009 | 3953 | 6186 | 56% |
| 纯 PD eager | 4096 | 2.74 | .46 / .78 | .302 | .050 | .165 | .012 | 6550 | 5612 | 57% |
| 修正前仅编译 Actor | 1024 | 1.97 | .24 / .23 | .281 | .050 | .178 | .011 | 2507 | 6727 | 53% |
| 修正前编译 Actor+WM+TD(λ) | 1024 | .82 | .21 / .22 | .020 | .043 | .188 | .010 | 2506 | 5945 | 56% |
| **修正后编译 Actor+WM+TD(λ)** | **1024** | **.95** | **.25 / .27** | **.026** | **.044** | **.184** | **.010** | **2523** | **7027** | **55%** |

修正后中位数对应 63.4 次 Actor 更新/min、253.5 次 WM 更新/min、约 138k 想象步/s 和 2,163 真实步/s，为旧 M1 eager 约 6.8 倍、Go2W 长程真实吞吐的约 51%。三轮范围为 .920–1.835 s，前两次操作的计时会受缓存、内存换页和独立审计进程影响。第一轮 397.8 s 含 WM、H32 前后向、TD(λ) 的冷编译及首轮更新。四轮的有效 imagination 计数与匹配的 eager 完全相同。过程回报最大绝对差 1.34×10⁻⁵，预裁剪梯度范数最大绝对差 1.17×10⁻⁵。错误版本的吞吐仅用于呈现编译开销和定位过程，正式推荐使用修正后的版本。

继续使用 CPU Replay。检查了 UniLab 的 `SharedWeightSync`、APPO 有界队列及 SAC 的 pinned 和设备双缓冲。相同输入的早期全图路径，pageable/pinned 的 H2D 中位时间约 9.6/12.1 ms，pinned 含 staging 拷贝，两个候选按序执行，测量范围重叠。现阶段保留 pageable 作为正式配置。CPU 采集和跨设备传输分别约 .184 s 和 .010 s，批次计时仍以 GPU 更新为主。异步可重叠的上限在当前测量约 20%，工程上还需引入权重版本、真实时间连续性和快照边界处理。本轮未引入异步 collector。参考条件保留逐步重建，编译融合条件张量操作。增加独立参考特征缓存尚未验证收益。


用已推荐的 SI OU 配置从纯 PD 冷起点采集 13 个单位，在复用 Inductor 磁盘缓存时，首个联合周期 6.10 s，后续三轮为 .778–.806 s，中位 .789 s。相当于 76.0 Actor 更新/min、304 WM 更新/min、约 166k 想象步/s 和 2,596 真实步/s。三轮峰值显存 2,523 MiB，均执行 2048×H8 和 4096×H32 的有效批。该运行用于验证配置和缓存复用。

固定批编译对拍覆盖 H1/H8/H32，Actor 梯度相对 L2 分别为 1.59×10⁻⁷、4.14×10⁻⁷、3.78×10⁻⁶。H32 的 TD(λ) 目标相对差 2.05×10⁻⁶，Adam 参数增量相对差 2.95×10⁻⁴。实际 H8 的 WM 裁剪后梯度相对差 3.75×10⁻⁷。32 步逐步比对中参考帧、任务状态和放置事件历史无分歧。Dynamo 记录五个特化图、零 graph break。小规模真实 Replay 的连续回报与 bootstrap 梯度范数分别为 .601 和 .00219。两个环境中的定向测试合计 105 次通过，含一项重复的 FK 旋转向量测试。完成了四个保留场景的完整出生装载冒烟和 16 个 RSI 物理起点的动作响应对拍。

预热后用 `torch.profiler` 捕获 256 行单步前后向，记录约 6,774 次 CUDA launch，6,949 个 CUDA 事件，设备事件时间总和 39.2 ms。分段主机派发墙钟包含参考条件 11.9 ms、Encoder .43 ms、History/Decoder .59 ms、Motor 映射 .62 ms、物理积分 4.94 ms、TCP FK 7.62 ms、任务更新 2.97 ms、奖励 2.92 ms，其中轮腿运动学 1.31 ms。分段包含 profiler 开销，嵌套区间不可相加。独立 CUDA Event 测量了完整 H32 前后向及 H8 更新。真实整批速度采用无 profiler 的四轮学习测量。

[性能逐轮与 profiler](results/m1_supermimic_pd_reward_acceleration/performance.json) · [编译数值对拍](results/m1_supermimic_pd_reward_acceleration/numerical_parity.json) · [实际执行器参数](results/m1_supermimic_pd_reward_acceleration/actuators.json) · [真实控制与奖励](results/m1_supermimic_pd_reward_acceleration/physical_reward.json)

## 训练配置与命令

正式配置使用 2,048 环境 × 1 步、512 帧 CPU Replay、WM 2048×H8 每单位 4 次、Actor 4096×H32 每单位一次、Critic 5×4 和 Target EMA .02。名义 WM、Actor 转移比分别为 32:1、64:1。FP32，WM/Critic LR 2e-4，Actor 基础 6e-5，γ=.99，λ=.95。WM 预热 300 单位，从第一个 Actor 更新开始按 1000 次更新 ramp，之后保持基础 LR，获批的长训预算可通过 `--actor-decay` 设置余弦长度。正式起点为新的纯 PD WM、Actor 和优化器。使用 10 个物理 worker 的 CPU affinity `0 2 4 6 8 10 12 14 16 18`，Torch CPU、OMP、MKL、OpenBLAS 单线程。探索建议显式传入四组 SI OU，ρ=.95。

运行前指定已经获批的墙钟预算。示例路径使用既有快照池。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
logs=logs/m1_multiball
run=$(mktemp -d "$logs/supermimic_pd.XXXXXXXX")
base=(--controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
      --clean "$logs/student_bc.VE5O70DU/demos"
      --snapshots "$logs/alternating_formal.xxI3R155/seed")
train=("${base[@]}" --envs 2048 --steps-per-env 1 --replay-frames 512
       --compile all --actor-micro 1024 --wm-micro 2048 --transfer pageable
       --noise-correlation .95 --noise-si .045 1.35 .045 .0035
       --max-minutes "${M1_BUDGET_MINUTES:?set the approved training budget}")
python -u scripts/m1_supermimic_training.py train "${train[@]}" --output "$run/train"
```

用新的输出目录续训。时间和迭代预算按累计进度解释。

```bash
python -u scripts/m1_supermimic_training.py train "${train[@]}" \
  --resume "$run/train/latest" --output "$run/continued"

tail -F "$run/train/training.jsonl" | jq -c '{
  iteration, counts, cycle_s, collect_s, gpu_utilization, peak_cuda_mib,
  wm_valid_fraction, actor_valid_fraction, actor, critic, dev_score
}'
```

最终保留集使用完整出生。开发集选择和保留集评估独立。

```bash
checkpoint="$run/train/final"
python -u scripts/m1_supermimic_training.py evaluate "${base[@]}" \
  --device cpu --split test --checkpoint "$checkpoint" --output "$run/held_out"
python -u scripts/m1_supermimic_training.py diagnose "${base[@]}" \
  --device cpu --per-count 2 --probes 16 --checkpoint "$checkpoint" --output "$run/wm_response"
python -u scripts/audit_m1_tracking_learning.py "$checkpoint" "$run/parity" \
  --micro 1024 --wm-micro 2048
```

本轮运行均为限步验证。短程 WM 响应、模型接触质量和长期全身跟踪效果有待后续训练检验。
