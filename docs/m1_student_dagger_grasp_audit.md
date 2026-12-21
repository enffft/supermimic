# CoMotive M1 Student 在线 DAgger 与抓取失败专项审计

审计基线为 `761bea7`，使用 C 组 Teacher 和 Student block 5220、5351 的既有权重。新增实验均在 MuJoCo 进行，辅助抓取保持启用。审计只读取历史训练数据和 checkpoint，新增诊断回放及梯度计算均未执行优化器更新。

## 核心发现

1. **Final 的首要失败条件是抓取窗口内 TCP 未进入捕获半径。已验证，优先修复关键运动阶段的监督覆盖。** 四个配对开发场景的失败球在捕获资格有效时最近只到 120.4、49.1、50.0、56.5 mm，均超过 45 mm。Final Encoder 即使配 Best Jaw 仍为 0/4，Best Encoder 配 Final Jaw 达到 3/4。冻结 Decoder 在两者之间逐张量相同。交叉实验支持 Encoder 所产生的运动控制漂移是主要因素，具体是哪一类训练数据或更新造成漂移仍待验证。[捕获实现](../src/supermimic/sugarv2/dynamic_reference.py#L775) · [物理结果](results/m1_student_dagger_grasp_audit/physical.json)
2. **Best 也会错过几何与闭合命令的重合窗口。已验证，优先与关键窗口采样一起处理。** 场景 352 第二球有 28 步同时满足距离和夹缝条件，闭合命令与这 28 步的交集为零。整段 Oracle Jaw 使该场景从投放一个球变为投放三个球。对自主 Jaw 的原始状态逐帧代入同帧 Reference Jaw，仍不存在可捕获帧。改善涉及抓取前轨迹的累积变化和后续接触响应，不能定位为最后一帧夹爪补偿。[逐帧曲线](results/m1_student_dagger_grasp_audit/grasp_352_ball2.png) · [配对视频](results/m1_student_dagger_grasp_audit/352_second_ball_best_vs_oracle.mp4)
3. **训练监督对关键阶段的覆盖偏少。样本分布已验证，造成此次退化的因果关系尚待检验。** Best 到 Final 的新采集数据只有 1.23% 为抓取、0.42% 为抬升。两端 ring 中跨 30 mm 的相邻标签切换约占可配对样本的 0.10%。Final 保存点采样规则下抓取与抬升合计约 1.44%，仅约 30 个样本/2048 批。困难 RSI 对这两阶段的初始状态加权幅度小。这个机制值得优先做单变量对照。[阶段分布](results/m1_student_dagger_grasp_audit/phase_distribution.csv) · [Replay 数值证据](results/m1_student_dagger_grasp_audit/replay.json)

## A. 在线监督合同与数据分布

`PhysicalDagger.collect` 在 MuJoCo step 前固定当前真实 state、reference clip/frame、gate，使用 `packed_inputs` 生成共享历史、Task、Command。Teacher 查询额外读取 future，仅用于 latent 与动作标签。Student 接收相同的前三项输入。Teacher 概率在历史合同为 0。经过 Motion23 → Motor23 映射后由物理执行，归档的 `executed_motor` 与专家 SI 标签分开保存。通过状态、warning、native reset 和实际控制目标校验的行才进入 ring，有限终止行也保留监督。下一步物理动作历史读取实际 `lane.last`。十帧历史、参考冻结、换球和恢复都使用当前物理 lane 的时钟与 gate。RSI 恢复把参考、gate、Motor23、历史和 CONNECT 状态一同写回，然后才构造本步输入。[采集实现](../src/supermimic/sugarv2/student_dagger_train.py#L359) · [历史与参考输入](../src/supermimic/sugarv2/command_latent.py#L110) · [RSI 恢复](../src/supermimic/sugarv2/tracking_rsi.py#L290)

| 保存点 | 真正连续的相邻历史配对 | previous Motor23 最大误差 | 存档 latent 解码后运动标签最大误差（混合 SI） | 夹爪值超出合法相邻参考值的行 |
|---|---:|---:|---:|---:|
| Best | 130,001 | 0 | 7.99e-6 | 0 |
| Final | 130,008 | 0 | 7.03e-6 | 0 |

相邻配对以 ring 的真实时间顺序、1024 lane 步长及九帧历史逐元素相等核实。历史 ring 没有完整 state、future 与 gate，故能复算历史 latent 对应的动作，看不到当时编码端完整 future。夹爪标签在正常控制使用 `command_frame` 的下一帧并受当前段终点限制，篮筐等待时保持当前帧。Teacher Encoder 的 future 以当前 control frame 开始，并受抓取、抬升和篮筐时钟限制。这是命令与物理观测的既有前馈合同。按允许的当前帧/下一帧对照，262,144 个 jaw 标签全部精确匹配。由于 ring 缺 gate，两个候选相同或无法区分时不能独立验证到底使用了哪一帧。未发现一帧错位证据。[Teacher 标签](../src/supermimic/sugarv2/student_dagger.py#L114) · [参考命令帧](../src/supermimic/sugarv2/dynamic_reference.py#L678) · [详细复算](results/m1_student_dagger_grasp_audit/replay.json)

### 阶段分布

采集阶段使用原训练日志。ring 阶段按历史 clip/frame、任务离场边界及 place mode 重建，释放由参考 jaw 和时间推定，投放与撤离的精确分界存在不确定性。训练采样列按保存点的 50% 最新块与 50% 整池重算期望值。历史 SGD 抽样索引未归档。Loss 为保存点模型在该 ring 的逐样本归一化 MSE 按阶段聚合，Action 为腿、轮、臂三组等权，Latent 列未乘 0.1。

| 阶段 | 截至 Final 采集数 | Final ring % | Final 期望抽样 % | Action | Latent | Jaw |
|---|---:|---:|---:|---:|---:|---:|
| 接近 | 8,236,389 | 18.01 | 17.96 | 3.28e-4 | .01058 | 4.83e-6 |
| 转向 | 5,736,958 | 15.45 | 15.72 | 1.14e-3 | .04197 | 3.88e-7 |
| 抓取 | 1,819,246 | 1.24 | 1.10 | 3.67e-4 | .01289 | 7.34e-3 |
| 抬升 | 276,718 | .44 | .34 | 5.55e-4 | .02510 | 1.67e-4 |
| 运输 | 7,637,322 | 20.06 | 19.64 | 2.17e-4 | .00765 | 8.32e-6 |
| 对准 | 15,898,769 | 34.33 | 35.19 | 8.37e-4 | .03060 | 2.77e-6 |
| 投放 | 115,837 | .20 | .19 | 2.46e-4 | .00661 | 2.49e-4 |
| 撤离 | 4,114,153 | 10.27 | 9.85 | 2.97e-4 | .00837 | 1.52e-4 |

Best ring 抓取/抬升占 1.52%/.43%，期望抽样 1.51%/.25%。最新部分在此两端对抬升分别起削弱、再放大作用，未见 50/50 规则持续单向压低全部操作样本。覆盖窗口仅 16 个满块，Best 到 Final 相距 131 块，原 Best ring 的在线行已全部换出。跨阈值标签切换 Best 为 124/130001 对，Final 为 131/130008 对。闭合标签占 65.39% 和 55.62%，保持闭合也属于大量稳态样本。抓取阶段只占 Final ring 的 1.24%，按逐阶段 Jaw MSE 与行数加权约占 ring 总 Jaw 平方误差的 81.6%。数据说明转换样本稀少、操作误差集中，暂不足以判定简单保持样本主导夹爪梯度。按重建球序，Best 环中第 1–4 球为 34334、44351、33603、18784 行，Final 为 33807、42362、35177、19726 行。四球样本的机会仅来自四球布局，不能把这一计数直接解释为后续球系统性缺样。[双保存点表](results/m1_student_dagger_grasp_audit/phase_distribution.csv) · [采样实现](../src/supermimic/sugarv2/student_dagger.py#L172)

### RSI 与终止

累计启动 8513 次出生、8299 次均匀 RSI、11463 次困难 RSI，即 30.11%／29.35%／40.54%。按 Final 保存的桶和分布权重计算，抓取＋抬升约占均匀 RSI 的 2.16%、困难 RSI 的 2.35%。Best 同口径约 2.16% 与 2.31%。已有失败率先验、衰减和同 clip 前序传播提供有限的操作阶段初始化增量。真实梯度覆盖还取决于初始化后的停留长度。快照计数、启动概率与采集比例各自对应不同的统计口径。

严重偏离终止累计 1285，Best 至 Final 无新增，四个 Final 专项失败都由合法的抓取等待超时结束。此区间的退化没有显示为严重偏离提前终止直接剔除样本。真实失败状态在 WAIT 已累计 5 步后截取，6 个快照各分支 50 步，Teacher 在 352 第二球恢复 CONNECT、抬升并推进 30 帧，其余 5 个快照在 1 秒内没有捕获。对三个 Final 首球快照，Teacher 降低了末端距离，但仍在 45 mm 外。现有结果同时包含可纠偏及受限案例，无法据此断定困难 RSI 样本普遍不可恢复。历史初始化分布也未归档逐起点接管结果。[困难采样实现](../src/supermimic/sugarv2/tracking_rsi.py#L176) · [同状态接管结果](results/m1_student_dagger_grasp_audit/branches.json)

## B. 物理回放与失败分类

### 验证布局配对

验证布局 541、588、352、789 各代表 1、2、3、4 球。每路从同参考、同出生状态、无 jitter 开始。整段 Oracle Jaw 对比从第一步起可改变物理接触、历史和后续运动。WAIT 快照分支保留真实 qpos、qvel、控制、历史、任务及辅助状态，从同一个中途状态开始。两类实验均使用原控制与成功判据。

| 策略 | 541 投放 | 588 投放 | 352 投放 | 789 投放 | 完整成功/4 |
|---|---:|---:|---:|---:|---:|
| Teacher + Reference Jaw | 1 | 2 | 3 | 4 | 4 |
| Best 自主 | 1 | 2 | 1 | 0 | 2 |
| Best + Oracle Jaw | 1 | 2 | 3 | 1 | 3 |
| Final 自主 | 0 | 0 | 0 | 1 | 0 |
| Final + Oracle Jaw | 0 | 1 | 0 | 1 | 0 |
| Best Encoder + Final Jaw | 1 | 2 | 1 | 4 | 3 |
| Final Encoder + Best Jaw | 0 | 1 | 1 | 1 | 0 |

### 捕获条件与窗口

物理步前检查 TCP 到球距离 ≤45 mm、球在工具坐标系的 `abs(local_x)` ≤ max(物理单侧 jaw slide, 命令 jaw slide)、目标 jaw slide <30 mm，且处于未 PLACE、未 RELEASED、未 PLACED 状态。首次 CONNECT 利用当前球与工具变换建立锚点。姿态影响局部坐标与 TCP 几何，接近速度无独立的 early CONNECT 阈值。实际开度用于夹缝检查，闭合条件由执行命令决定。抬升还需真实球高、保持计数和参考相位，捕获与抬升在数据中独立记录。全 28 条回放的逐步捕获布尔复算与实际 CONNECT 建立信号一致。[捕获及抬升实现](../src/supermimic/sugarv2/dynamic_reference.py#L775) · [MuJoCo 锚点与控制步](../src/supermimic/sugarv2/dynamic_unilab.py#L240)

| 自主策略 | 失败球 | 最近距离 | 距离与夹缝同时成立步数 | 直接原因 |
|---|---|---:|---:|---|
| Best 352 | 第二球 | 21.3 mm | 28 | 几何合格时命令仍开 |
| Best 789 | 第一球 | 88.5 mm | 0 | 捕获半径未满足 |
| Final 541 | 第一球 | 120.4 mm | 0 | 捕获半径未满足 |
| Final 588 | 第一球 | 49.1 mm | 0 | 捕获半径未满足 |
| Final 352 | 第一球 | 50.0 mm | 0 | 捕获半径未满足 |
| Final 789 | 第二球 | 56.5 mm | 0 | 捕获半径未满足 |

Best 352 第二球最近点的局部 X 为 9.8 mm，预测及实测 jaw 都约 50 mm。首次参考闭合步上，Student 命令 28.2 mm、实测 29.0 mm，TCP 距离已达 50.5 mm。整段 Oracle 回放在其对应参考闭合步为 41.8 mm，成功建连。该现象是接近与闭合不同步，包括几何窗口早于参考闭合，不能单独归因于夹爪硬件或 PD 滞后。已等待后从相同状态替换 Reference Jaw 未恢复捕获，Teacher 全量接管恢复。Best Oracle 789 的第二球也出现 23 步几何合格、无闭合重合，说明仅使用参考开度仍可能错过物理接近窗口。未观察到夹缝、姿态或实际开度异常单独成为这些自主失败的直接阻塞。已有保留测试中的掉球、抬升及投放超时并未在这组失败窗口中重复出现，尚无法推广其上游根因。[逐场失败分类](results/m1_student_dagger_grasp_audit/failure_classification.csv) · [完整捕获统计](results/m1_student_dagger_grasp_audit/physical.json)

![场景 352 第二球抓取窗口](results/m1_student_dagger_grasp_audit/grasp_352_ball2.png)

另一组曲线展示 Final 541 和 Best 789 的半径阻塞。图与视频以各自首次 Reference Jaw 低于 30 mm 的物理时刻对齐，保持 50 Hz 采样。NPZ 记录实际与参考 TCP、球及工具状态、局部位置、速度、三个 jaw 目标/实测信号、实际动作、gate、相位、CONNECT、接触及抬升。视频为 5 秒、1280×400、25 FPS 的既有物理轨迹画面，已检验可解码。[单球场景 541](results/m1_student_dagger_grasp_audit/grasp_541_ball1.png) · [四球场景 789](results/m1_student_dagger_grasp_audit/grasp_789_ball1.png) · [窗口数据与对照视频](results/m1_student_dagger_grasp_audit/)

## C. Best 至 Final 的训练退化

| 项目 | Best 或前 131 块 | Final 或后 131 块 |
|---|---:|---:|
| AdamW LR | 3e-4 | 3e-4 |
| AdamW 参数更新数 | 20,880 | 21,404 |
| AdamW 一阶矩范数 | .000918 | .001238 |
| AdamW 二阶矩范数 | 1.159e-5 | 1.369e-5 |
| 更新日志平均 Action MSE | .000610 | .000626 |
| 更新日志平均 Latent MSE | .02178 | .02198 |
| 更新日志平均 Jaw MSE | .0000497 | .000102 |
| 更新日志梯度 P95 | .01567 | .02134 |
| 更新日志最大梯度 | .02353 | .03998 |
| 梯度裁剪触发 | 0/524 | 0/524 |

Encoder 参数相对 L2 变化 7.46%，Jaw Head 变化 5.80%。两个导出策略的 Decoder 张量与当前 Teacher 完全相同，原训练每次保存时还校验 Teacher 与初始参数一致。固定 Best ring 输入时，Final 在抓取阶段的 Action MSE 从 1.99e-4 增至 2.70e-4、Latent MSE 从 .00728 增至 .01082、Jaw MSE 从 .000966 增至 .00369。抬升的 Latent MSE 从 .00784 增至 .01828。Best ring 抓取状态的最佳到末期动作输出差中，臂 J2 的 RMS 为 .044 rad，差异最大的轮为 .265 rad/s，jaw 目标 RMS 为 2.30 mm。相同输入上的差异以及模块交换共同支持末期控制映射漂移。交换模块后 Jaw 仍读取其配对 Encoder 的 latent，结论限于此诊断组合和四个验证布局。[逐阶段与逐通道差异](results/m1_student_dagger_grasp_audit/replay.json) · [模块交换闭环结果](results/m1_student_dagger_grasp_audit/physical.json)

- **学习率。** 梯度有所上升且保持有限，离裁剪阈值 1 仍很远，更新 524 次即可出现明显输出漂移。现有实测不能单独确认 LR 过大，尚无同 Replay、同起点的 LR 对照。
- **Replay 与遗忘。** 原 ring 被完全换出，旧状态上的操作误差上升，符合操作监督覆盖变化可能引发遗忘的解释。新样本分布、AdamW 状态和相邻更新共同变化，因果未确定。
- **Jaw Loss。** 阈值切换稀少，抓取阶段本身的 Jaw MSE 明显变差。稳态样本在数量上占多数，尚无足够证据判定它们主导了 Jaw 参数梯度。
- **Latent 和 Action 梯度。** 各在保存点抓取＋抬升样本上测量 Encoder 梯度，余弦为 +.60 和 +.79。乘 0.1 后 Latent 梯度范数约为 Action 的 3.9 倍和 5.7 倍。结果显示该批次主要方向一致，局部或不同样本上的梯度竞争仍未知。
- **冻结 Decoder。** 输入存档专家 latent 后，冻结 Decoder 可复现实际 Teacher 标签，Teacher 在四个验证布局全部完成。当前证据支持冻结 Decoder 有足够能力执行这些诊断轨迹，Student 可观测输入能否在所有相似状态下辨别正确 latent，以及纠偏状态的 Decoder 表达限制，仍未证实。

## 下一轮最小对照

1. 在现有 Replay 候选中记录实际 phase、task、jaw 切换及捕获窗口条件，并在一个短程对照中给抓取前后、初始抬升与释放窗口保留小份额采样。保持其余样本和训练设置，记录实际 batch 命中数和有效样本年龄。验收比较固定窗口中速度/关节目标误差、45 mm 入窗率、闭合与几何联合步数、实际捕获/抬升以及多球完整完成率。先确定覆盖调整是否使同样更新数后的旧抓取窗口误差减少。
2. 在相同最优起点与训练预算下保留更密的短程 checkpoint，用更广的固定验证布局监测抓取和抬升阶段。用相同输入集跟踪 Encoder 输出与 Jaw 阈值通过率。先核实退化能否复现，再决定是否独立测试学习率或约束参数更新。四场案例可用于验收机制，整体性能仍需独立留出集复核。

## 复现、权重与证据边界

使用 `go2_unilab`、seed 731、CUDA 和逻辑 CPU 0–18 中的偶数编号。Teacher SHA256 为 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`。Student Best 为 `3e40b75743ee01b1725759e3e7f321a3b65cf81cc1ad11878a6ce45c0dd2b703`，Final 为 `182a44175883eaee54a470d0cbd710279b8f4eb3da81cb09f54c30546210165c`。完整状态分别读取 `train/checkpoint_00005220/state.pt` 与 `train/checkpoint_00005351/state.pt`（后者为 `train/latest` 指向的保存点）。完整状态记录 1024 env、容量 131072、8 步采集块、4 次 2048 样本更新，Actor/环境配置详见 Replay JSON。独立测试保持原 69% 与 22% 的历史结果，本轮新增仿真只使用四个验证布局。完整 28 条 NPZ 诊断回放及生成日志留在本地 `logs/m1_multiball/student_dagger_grasp_audit_20261221_183241/`，提交中保留关键窗口原始数据。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
out="$logs/student_dagger_grasp_audit_$(date +%Y%m%d_%H%M%S)"
args=(
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
  --clean "$logs/student_bc.VE5O70DU/demos"
  --teacher "$logs/tracking_only_reward.yhbSXyol/C/final/teacher.pt"
  --run "$logs/student_dagger_formal_20261221_144416"
  --output "$out" --device cuda
)
python scripts/audit_m1_dagger_grasp.py "${args[@]}" --mode physical
python scripts/audit_m1_dagger_grasp.py "${args[@]}" --mode replay
python scripts/plot_m1_dagger_grasp_audit.py --trace-dir "$out" --output "$out/figures"
```

新增脚本均为独立诊断入口。历史梯度 batch 的实际逐行索引、Replay 写入时的完整物理 gate、精确阶段及长期困难片段接管结果不可从现存档案恢复。四场验证与六个等待快照支持此处列出的机制及具体病例，未量化它们在 100 个保留布局的发生比例。报告交付后停在审计阶段。
