# CoMotive M1 全身关节跟踪与辅助夹取重训

**Pure PD · Assisted Grasping · Reference-controlled Gripper**

## 正式训练与保留集结果

2026 年 12 月 17 日 19:16:57 开始，19:37:23 退出（北京时间）。计划预算为 360 分钟，实际运行 20 分 26 秒，其中训练计时约 20 分钟。第 1,550 周期的 H8 World Model 更新在裁剪前检测到非有限梯度范数并退出。第 1,549 周期是最后一个完整记录，累计 **3,172,352** 个真实转移、**6,168** 次 WM 更新、**1,249** 次 Actor 更新及 24,980 次 Critic 更新。只完成了一次 3M 开发评估，当时四场均跌倒。训练在第一个 30 分钟保存点之前退出，因此唯一已训练的可评估权重为 **3,000,320 步的 Best**，同一步的 WM 和 Critic 权重也已保存。`latest` 指向第 0 步初始化状态。没有 Final 或退出前的可恢复权重。[运行摘要](results/m1_supermimic_joint_grasp_retraining/formal_summary.json) · [四场开发评估](results/m1_supermimic_joint_grasp_retraining/development.csv)

### 独立保留集

对同一组 100 个保留布局从完整出生做确定性 MuJoCo 闭环评测，1–4 球各 25 场。逐个核对了 episode ID 与 layout 标识。表中三组均使用 **Assisted Grasping / Reference-controlled Gripper**。其中旧 Best 复测使用上一轮保留的 Actor 权重，评测时启用本轮协议。[300 条配对逐场结果](results/m1_supermimic_joint_grasp_retraining/paired_scenes.csv)

| 评测权重 | 保存步数 | 首球辅助捕获 | 首球真实抬升 | 稳定落框 | 完整成功 | 跌倒 | 控制步数中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 本轮 Best | 3,000,320 | 0/100 | 0/100 | 0 | 0/100 | 100/100 | 34 |
| 本轮 Latest（初始化） | 0 | 0/100 | 0/100 | 0 | 0/100 | 0/100 | 743 |
| 上轮 Best（同协议复测） | 18,001,920 | 98/100 | 0/100 | 0 | 0/100 | 0/100 | 566 |

本轮 Best 在 31–89 步跌倒，四种球数均为 25/25。TCP 到首球的最近距离中位数为 1.499 m。场均底盘 XY、腿、臂、TCP RMSE 分别为 0.118 m、1.883 rad、2.025 rad、0.465 m。各场 RMSE 只累计到终止，Best 的误差因此只覆盖起步约 0.6–1.8 秒。初始化权重保持站立，100 场均在抓取等待处超时。

上轮 Best 在原 Actor 夹爪协议下首球捕获为 0/100，TCP 最近距离中位数为 4.92 mm。用同一份权重改为本轮协议复测，TCP 最近距离中位数为 6.38 mm，98 场捕获后在安全抬升处超时，另外 2 场在抓取等待处超时。两种协议下首球双指接触均为 0/100。辅助协议能在旧策略已经到达的场景建立 CONNECT，实际抬升仍然缺失。[上轮原协议数据](results/m1_supermimic_pd_formal/scenes.csv) · [本轮配对数据](results/m1_supermimic_joint_grasp_retraining/paired_scenes.csv)

场景 16 单环境复跑与批量评测均在第 34 步跌倒。在第 22 步，FAR 膝关节参考为 −1.815 rad，Actor 给定 +2.751 rad，MuJoCo 执行后为 +2.557 rad。34 步中 FAR、RAR、RBL 三个膝的目标符号分别有 28、25、15 步与参考相反。反向目标仍出现在 Actor 端。跨场平均的 FAR、FBL、RAR、RBL 膝 RMSE 分别为 3.593、0.583、3.439、2.004 rad。[场景 16 参考、动作和实际角度](results/m1_supermimic_joint_grasp_retraining/scene16_knee_tracking.csv)

### 数值失稳时间线

| 周期 | 真实转移 | 观察 |
| --- | ---: | --- |
| 537 | 1,099,776 | Actor 裁剪前梯度范数首次超过 10³（1,177） |
| 827 | 1,693,696 | Actor 梯度范数约 2.99×10⁵ |
| 1,373 | 2,811,904 | 此周期日志前首次出现 MuJoCo QACC 不稳定警告 |
| 1,409 | 2,885,632 | 真实奖励批均值短暂降到 −1,254.6 |
| 1,465 | 3,000,320 | 保存 Best，开发集四场均在起步跌倒 |
| 1,484 | 3,039,232 | WM 梯度范数首次超过 10²，达到 3.68×10³ |
| 1,510 | 3,092,480 | 真实奖励批均值降至 −15,437，此时 WM 已持续发散 |
| 1,548 | 3,170,304 | WM 梯度范数峰值 2.79×10¹⁸，基座角速度 H8 RMSE 约 4.63×10⁴ rad/s |
| 1,549 | 3,172,352 | Actor 想象过程回报降至 −1.17×10⁸，终端价值贡献为 0 |

退出堆栈定位到 `fit_world_model → optimizer_step → clip_grad_norm_`。该检查拒绝了出错的 WM 优化器步。现有异常批保存只覆盖 Actor 更新，该次 WM 样本及逐项奖励没有保存，无法判断非有限的是哪个具体张量，也无法区分单个梯度已非有限与范数计算溢出。日志显示 Actor 梯度异常和真实物理告警均先于 WM 梯度数量级暴涨，具体因果顺序还需抓取异常输入才能确认。[逐周期指标](results/m1_supermimic_joint_grasp_retraining/training_timeline.csv) · [WM 裁剪入口](../src/supermimic/sugarv2/tracking_model_learning.py)

![真实回报、想象回报和裁剪前梯度范数](results/m1_supermimic_joint_grasp_retraining/training_stability.png)

### Best 的 WM 与训练吞吐

用 Best 同一步的 WM 权重在 24 个真实起点上施加相反的 Motor23 扰动。下表为关节速度响应方向的余弦中位数。H1 的腿、轮、臂幅值增益中位数分别约为 1.01、1.71、0.99。H32 三组方向中位数均接近零，幅值增益分别约为 3.36、7.83、0.50。夹爪在这批 H1 探针上没有测到非零的模型速度响应。这组结果反映的是固定动作扰动下的模型误差，尤其是轮速 H8 已出现负向响应。[逐通道 WM 响应与幅值](results/m1_supermimic_joint_grasp_retraining/formal_wm_best.json)

| 组 | H1 | H8 | H16 | H32 |
| --- | ---: | ---: | ---: | ---: |
| 腿 | 0.787 | 0.514 | 0.039 | −0.091 |
| 轮 | 0.950 | −0.538 | −0.412 | 0.029 |
| 臂 | 0.942 | 0.882 | 0.174 | −0.102 |

在 800 个训练布局的实际运行中，排除预热、前五次 Actor 更新和开发评估后的 1,243 个周期，耗时中位数为 **0.818 s**，P95 为 1.020 s。对应 2,504 真实转移/s、16.0 万想象转移/s、73.4 Actor 更新/min、293.5 WM 更新/min。Actor 前向和反向中位数分别为 0.226 s 与 0.232 s，WM 单次更新 0.0228 s，采集 0.135 s，Critic 0.0415 s。CUDA 峰值分配为 2,539 MiB，进程 RSS 峰值为 9,580 MiB。以上是退出前完整周期的吞吐。[时间与资源数据](results/m1_supermimic_joint_grasp_retraining/formal_summary.json)

### 复现本轮 Best

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
logs=logs/m1_multiball
run="$logs/supermimic_joint_grasp_20261217_1916.sB7S8J7t"
python scripts/m1_supermimic_training.py play \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/student_bc.VE5O70DU/demos" \
  --checkpoint "$run/train/best" --episode-id 16 --cpus 0
```

使用相同的 100 个保留场景复现三组评测与 Best 的 WM 响应。

```bash
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/student_bc.VE5O70DU/demos"
snapshots="$logs/alternating_formal.xxI3R155/seed"
out=$(mktemp -d "$run/recheck.XXXXXXXX")
for name in best latest; do
  python scripts/m1_supermimic_training.py evaluate \
    --controller "$controller" --clean "$clean" --checkpoint "$run/train/$name" \
    --split test --device cpu --batch 20 --output "$out/$name"
done
python scripts/m1_supermimic_training.py evaluate \
  --controller "$controller" --clean "$clean" \
  --checkpoint "$logs/supermimic_pd_20261217_0600.WYi4Prxb/train/best" \
  --split test --device cpu --batch 20 --output "$out/historical_best_assisted"
python scripts/m1_supermimic_training.py diagnose \
  --controller "$controller" --clean "$clean" --snapshots "$snapshots" \
  --checkpoint "$run/train/best" --per-count 4 --probes 24 --device cpu --output "$out/wm_best"
```

## 重训前的关节反向来源

上一轮保留场景 16 的 FAR 膝关节参考为 −2.676 rad，Actor 的位置目标为 +2.639 rad，MuJoCo 实际到达 +2.610 rad。反向目标出现在 Actor 端。23 通道正负扰动的 SI 执行误差最大为 1.79×10⁻⁷，参考生成器与运行时轮速方向一致，TCP 与原生 FK 误差低于 0.5 μm。仓库 URDF、编译后的关节轴、关节限位及位置伺服边界一致。四个膝关节的机械模型范围均为 [−2.801, +2.801] rad。800 条训练参考中前膝为负角、后膝为正角，均处于机械模型范围内。保留模型轴、符号、关节顺序、Motor23 边界和 50 Hz 控制。腿部 PD 仍为 250/9，机械臂为 32/1，采用 5 ms 物理步长和四个子步。末端 J6 保留原位置中心和上下限。[历史关节对拍](results/m1_supermimic_pd_formal/joint_contract_probe.json) · [逐关节边界和执行器参数](results/m1_supermimic_joint_grasp_retraining/joint_limits_and_historical_rollout.json)

对位置误差使用限位关节的直接机械坐标。每个关节分别计算指数跟踪和 Pseudo-Huber 惩罚，再在腿或臂内取均值。指数尺度均为 0.25 rad，惩罚尺度均为 0.5 rad。腿部权重为 0.40 和 0.20，臂部为 0.30 和 0.15。单个膝关节偏差 5.29 rad 时，旧组奖励约为 1.26×10⁻¹⁷，新腿部奖励约为 0.206，误差方向的梯度约为 −0.0332/rad。曲线覆盖单膝、四膝、全腿与固定 TCP 时的机械臂位置误差。[0–6 rad 曲线数据](results/m1_supermimic_joint_grasp_retraining/joint_reward_curves.csv)

![新旧关节奖励和误差梯度](results/m1_supermimic_joint_grasp_retraining/joint_reward_curves.png)

用同一批真实状态与事件离线重算，位置奖励以外的项保持相同。成功 Residual Controller 四场的每步腿位置奖励均值由约 0.194 增至 0.389，原 Best 异常场景 16 由约 0.0011 降至 −0.498。随机 Actor 四场的每步腿位置奖励均值约 0.267，仍低于成功运动。上述成功轨迹的总回报均值由 4.60 增至 4.89，异常场景由 4.29 降至 3.86。其余跟踪、事件和正则项沿用已有配置。[轨迹奖励分项](results/m1_supermimic_joint_grasp_retraining/assisted_physical_probe.json)

## 辅助协议与快照兼容

每个控制步从现有参考命令帧读取两指单侧滑移量的均值，经同一个 Motion23 → Motor23 映射执行。训练、开发评估、保留测试和播放共用该映射。Actor 模型仍输出 23D，实体执行夹爪通道由参考覆盖，探索加入腿、轮及臂，Replay 与历史缓冲记录实际执行命令和实际测量状态。夹爪奖励衡量实际开度跟踪。

当前待抓球进入 TCP 的 45 mm 范围，球心在工具 X 方向落入指间，且参考开度小于 30 mm 时，约束在同一控制步启用。捕获锚点来自当前真实球体与工具位姿。既有参考时钟在合法捕获后能越过抓取等待，抓取奖励与放置模式仍要求实际抬升 35 mm 和既有保持条件。连续三帧张开后，放置模式下篮口上方释放的球由 MuJoCo 自由积分。非法张开触发掉球。篮内支撑、稳定落框、退避与换球仍沿用原任务判据。

四个完整出生开发场景 541、588、352、789 覆盖 1、2、3、4 球。原 Residual Controller 在 10 个球上均完成辅助捕获、后续真实抬升、合法释放和稳定落框。捕获前球高度相对出生点为 −0.46 至 −0.33 mm，TCP 距球心为 7.65 至 15.11 mm。捕获所在步已启用约束，释放所在步约束已关闭。上一轮 Best 在这四场都能辅助捕获首球，随后在实际抬升不足时进入等待超时。随机策略四场结束时与球相距约 1.74–1.82 m，均无附着。[物理逐事件记录](results/m1_supermimic_joint_grasp_retraining/assisted_physical_probe.json)

真实 Replay 的 `connected` 表示该物理步实际启用的约束。想象在 WM 前复用捕获和释放函数，并以同一 connected 标志启用球体工具坐标系跟随。WM 保持 113D 输入。其球体跟随是刚性锚点的运动学近似，MuJoCo 约束具有有限刚度，释放后的球速继续由物理或 WM 推进。87,740 个旧 RSI 快照保持原 Motor23 与历史，45,946 个在快照步已启用 CONNECT，1,804 个带有合法锚点并按旧协议在下一步启用。所有活跃或待启用锚点和上一动作均为有限值。继续使用 30% 完整出生、30% 均匀 RSI、40% 困难 RSI。[快照审计](results/m1_supermimic_joint_grasp_retraining/rsi_compatibility.json)

## 世界模型与后期数值异常

旧 Latest 的 24 个真实起点正负扰动显示 H1 腿、轮、臂速度方向余弦中位数分别为 0.697、0.897、0.967，幅值增益约 1.54、2.12、1.66。H32 余弦中位数接近零，幅值增益分别约 5,115、6,603、653。另在磁盘清理前，用 512 个固定真实 Replay 起点对比了 44.02M、52.38M 两个完整快照。原完整快照现已清理，数值证据已归档。后一个快照在 H1 即出现极大臂速与爪速，H8 以后仍有异常。Best 只保存了 Teacher，缺少与之同一步的 WM、Critic 和 Replay。历史崩溃批次也未保存，因此首次崩溃的具体算子和输入仍无法复现。[两组固定起点诊断](results/m1_supermimic_joint_grasp_retraining/joint_limits_and_historical_rollout.json) · [旧 WM 逐通道响应](results/m1_supermimic_joint_grasp_retraining/historical_wm_action_response.json)

新 WM 在积分后将腿、臂和夹爪位置投影至已核实的物理限位，到达边界时移除继续向外的速度。其余速度和仍指向行程内侧的分量保留。MuJoCo 的软限位接触仍可能产生瞬时穿透或高速度。想象遇到真的终止或换球边界后使用有限、已分离的真实起点作为固定形状吸收态，终止转移本身保留奖励，存活行保持完整的 H32 梯度以及软跌倒生存权重。保留梯度裁剪、非有限检查和周期 checkpoint。Actor 非有限退出写出 Replay 行列、完整起始输入、Actor/WM/Critic 权重、RNG 和逐步重新计算的状态、奖励及生存权重。

## 全尺寸验证与吞吐

38 个定向和旧控制路径回归测试通过，覆盖参考夹爪与零夹爪噪声、捕获方向、三帧释放、限位后内外向速度、硬终止回报、H8 自回归和 H32 BPTT 及微批梯度累积。全尺寸 GPU 烟测完成 8 次 Actor 更新、40 次 WM 更新和 160 次 Critic 更新。H1/H8/H32 的 Eager 和 Inductor 回报对拍通过，H32 梯度相对 L2 差为 1.13×10⁻⁷，Adam 参数增量相对差为 5.45×10⁻⁶。32 步内任务门状态、参考帧和硬生存掩码一致。WM H8 的梯度相对差为 8.75×10⁻⁷，Adam 增量相对差为 4.35×10⁻⁵，记录中没有 graph break。[逐步数值对拍](results/m1_supermimic_joint_grasp_retraining/eager_compile_parity.json)

以排除冷编译和开发评估的六个完整周期计，稳态中位数为 **0.838 s/周期**，范围 0.832–0.860 s。约 2,443 条真实转移/s、156,348 条 Actor 想象转移/s、78,174 条 WM 预测/s。Actor 71.6 次/min，WM 286.3 次/min。Actor 前向 0.250 s，反向 0.249 s，WM 单次更新 0.0255 s，Critic 0.0415 s，采集 0.127 s，其中物理约 0.063 s。Actor CPU→GPU 传输约 1.7 ms。CUDA 峰值分配 1,406 MiB，保留 1,892 MiB。两次包含首次编译的完整周期分别为 102 s（WM）和 145 s（Actor、回报），正式训练在 800 布局下另记录实际冷启动和稳态速度。短测仍以 Actor BPTT 为主要计算开销。[全尺寸短测](results/m1_supermimic_joint_grasp_retraining/compiled_smoke.json)

## 正式配置与复现

网络保持 Encoder 560→512→256→128→64、Decoder 854→512→256→128→23、WM 113→512→512→512→40。每周期 2,048 个真实转移、4 次 2,048×H8 WM 更新，1 次 4,096×H32 Actor 更新，微批 1,024，20 次 Critic 更新。Replay 为 512 帧，Target τ=0.02，WM/Actor/Critic LR 分别为 2e−4、6e−5、2e−4，300 周期预热，1,000 次 Actor LR ramp，FP32 Inductor 全编译，CPU Replay 分页传输。OU 的 SI 标准差为 0.045 rad、1.35 rad/s、0.045 rad、0 m，自相关 0.95。本轮从新 Actor、WM、Critic、Target、优化器和 Replay 初始化。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2
logs=logs/m1_multiball
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/student_bc.VE5O70DU/demos"
snapshots="$logs/alternating_formal.xxI3R155/seed"
run=$(mktemp -d "$logs/supermimic_joint_grasp.XXXXXXXX")
args=(--controller "$controller" --clean "$clean" --snapshots "$snapshots"
      --envs 2048 --steps-per-env 1 --replay-frames 512 --warmup 300 --actor-ramp 1000
      --device cuda --compile all --actor-micro 1024 --wm-micro 2048 --transfer pageable
      --noise-si .045 1.35 .045 0 --noise-correlation .95 --checkpoint-every-minutes 30)
python scripts/m1_supermimic_training.py train "${args[@]}" --max-minutes 360 --output "$run/train"
```

续训沿用 `args`，将 `--resume "$run/train/latest"` 与新的 `--output` 一起传入。预算以 checkpoint 中累计训练时间计。实时监控使用 `tail -f "$run/run.log"`。每 300 万步用四个固定开发场景完整出生评估，模型选择同时考虑任务成功、稳定放置、抬升、跌倒、掉球、捕获以及底盘、腿、臂和 TCP 跟踪。每 30 分钟保存完整状态，滚动保留三份，同时保留 Best、Latest、Final 和实际达到的 10M/25M/50M 阶段权重。

```bash
python scripts/m1_supermimic_training.py evaluate \
  --controller "$controller" --clean "$clean" --checkpoint "$run/train/best" \
  --split test --device cpu --batch 20 --output "$run/eval_best"
python scripts/m1_supermimic_training.py play \
  --controller "$controller" --clean "$clean" --checkpoint "$run/train/best" \
  --episode-id 16 --cpus 0
python scripts/m1_supermimic_training.py diagnose \
  --controller "$controller" --clean "$clean" --snapshots "$snapshots" \
  --checkpoint "$run/train/latest" --per-count 4 --probes 24 --device cpu --output "$run/wm_latest"
```
