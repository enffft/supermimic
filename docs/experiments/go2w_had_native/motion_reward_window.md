# Go2W HAD 运动奖励窗口缩短与长期价值验收

初始状态为原五小时全向训练的 `checkpoint_16200s.pt`。训练沿用 2,048 环境、H16、431 条合格参考、原控制频率和执行器配置。恢复 Actor、Critic、Target Critic、Adam、物理状态、本体与运动历史、参考调度及随机数状态。在独立目录记录校准和后训练时间。退化现象及改动依据见[原五小时训练诊断](diagnostics/README.md)。

参考库覆盖 150 条前后、80 条侧移、200 条偏航与 1 条站立参考。正式协议包含单轴稳态任务和不同指令之间的切换。当前库的合格复合指令数量为零。

## 奖励定义

令 `L` 为原参考周期窗口长度，`N` 为当前指令下已累积的有效帧数。相位搜索始终在无梯度下，用最后 `min(L,N)` 帧查找一个连续的、同指令的专家目标。运动评分从这个已选窗口尾部取样。

| 配置 | 相位匹配有效帧 | 轮腿运动奖励有效帧 | Actor 学习率 |
| --- | ---: | ---: | ---: |
| `omni.json` | `min(L,N)` | `min(L,N)` | 0.0003 |
| `omni_recent_h16.json` | `min(L,N)` | `min(16,L,N)` | 0.0001 |

设奖励窗口长度为 `K`。腿位置和轮速代价沿时间除以 `K`。腿运动代价按相邻有效关节位置差计算，沿时间除以 `max(K−1,1)`。`K=1` 时腿运动代价为零。轮速有效掩码继续在每帧内作用，姿态和轮速均与选中参考的同一时刻对齐。指令切换时参考历史从新指令重新计数。

\[
r_t=\frac{1}{1+0.2941 C_q+0.1765 C_{\Delta q}+0.0588 C_{\dot w}+0.2941 C_v+0.1765 C_{\omega_z}}
-0.001\lVert a_t-a_{t-1}\rVert^2
-0.01 C_{\mathrm{soft\ limit}}-20\mathbf 1_{\mathrm{failure}}.
\]

实际奖励直接进入 H16 Actor 目标和 Critic TD(λ)。完整窗口的运动代价通过已选相位计算并写入日志，最终将所有原版 MJLab 轨迹使用原完整窗口统一评分。评测分数使用五项跟踪代价，提前终止及动作平滑度在原始评测表独立报告。省略 `motion_reward_window` 或设为 `null` 即使用原完整窗口目标。

## 代码验收

在 ±0.05 m/s 侧移、±0.05 rad/s 偏航和 248 帧参考的 +0.02 rad/s 偏航上，原模式与短窗口模式的选中参考逐元素相同。有效历史长度 1、2、7、15、16 和完整参考均与直接切片计算一致。参考自跟踪代价低于 1e−7。将无效填充值改为 345 后相位和代价均不变。冻结动态专家的姿态以及使用反向参考均至少使部分抽样窗口的代价增加。28 路 RSI 与指令切换探针通过，物理位置连续，当前回报按旧指令结算，下一观测采用新指令。

TD(λ) 边界参考计算最大误差为 4.77e−7。失败没有末端价值梯度，时限截断使用重置前状态。2048/H16 工程短测完成 4 次仅 Critic rollout 和 24 次联合更新。校准期间 Actor 权重及 Adam 动量逐元素相同，加载 Adam 后实际 Actor 学习率为 0.0001。

### 同一批 270 分钟状态上的梯度

70 个起点，按六个单轴方向和站立均衡采样。误差对拍向 Actor 输出偏置施加配对扰动，重跑新目标的真实物理前向。这是逐起点方向对拍，接触和求解迭代路径可随扰动改变。

| 指标 | 原完整窗口 | 最近 16 帧 |
| --- | ---: | ---: |
| 侧移轮腿运动梯度范数中位数 | 0.238 | 0.637 |
| 侧移其它物理回报梯度范数中位数 | 1.028 | 1.023 |
| 偏航轮腿运动梯度范数中位数 | 0.222 | 0.801 |
| 偏航其它物理回报梯度范数中位数 | 2.162 | 2.172 |
| H16 物理回报解析与有限差分余弦 | 0.568 | 0.575 |
| 完整 H16 SHAC 解析与有限差分余弦 | 0.823 | 0.806 |
| 完整 H16 SHAC 解析与有限差分同号 | 65 / 70 | 66 / 70 |

侧移和偏航的运动梯度中位数分别增至 2.68 倍和 3.60 倍。新窗口在旧 Critic 下的 H16 实测目标变化与纯 220 步回报变化余弦仍只有 0.030。完成校准及后训练后，再使用共用探索噪声做同状态的长期对拍。

## Critic 校准

校准实际用时 361.15 秒，246 次 2048/H16 无梯度物理 rollout，共 8,060,928 控制步和 3,936 次 Critic 小批优化。Actor 更新计数保持在 5,684。GPU 设备已用显存峰值 4,806 MiB，控制步吞吐中位数 22,945 步/秒，硬物理错误数为零。前后各 20 次 rollout 的训练 Critic MSE 均值分别为 0.250 和 0.213。

价值复核使用原 270 分钟 checkpoint 的 140 个固定物理状态，按前进、后退、左右侧移、正反偏航、站立各取 20 个。校准前后 Actor 共用同一条 220 步物理轨迹和标准差 0.1 的动作噪声。纯回报由实测折扣奖励构成。加尾对照为两组估值补同一个校准前 Target Critic 尾值。固定 TD MSE 使用相同的 H16 TD(λ) 目标和校准前 Target Critic，供两组在线网络在相同目标下对比。

| 样本 | 纯 220 步 MAE 前 → 后 | 纯 220 步相关 前 → 后 | 加共同尾值 MAE 前 → 后 | 固定 H16 TD MSE 前 → 后 |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 5.36 → 5.03 | 0.397 → 0.564 | 6.68 → 6.22 | 0.181 → 0.410 |
| 前后 | 3.98 → 3.51 | −0.095 → 0.254 | 7.94 → 7.33 | 0.166 → 0.318 |
| 侧移 | 6.11 → 6.08 | −0.076 → −0.033 | 2.73 → 2.62 | 0.105 → 0.318 |
| 正向侧移 | 6.22 → 6.15 | −0.908 → −0.917 | 2.71 → 2.64 | 0.124 → 0.384 |
| 负向侧移 | 5.99 → 6.02 | 0.306 → 0.342 | 2.74 → 2.60 | 0.087 → 0.253 |
| 偏航 | 4.65 → 4.58 | 0.033 → 0.116 | 4.45 → 4.18 | 0.171 → 0.410 |
| 站立 | 8.07 → 6.88 | −0.371 → −0.333 | 16.49 → 15.30 | 0.384 → 0.775 |

复核起点的 Target Critic 预测范围由 [64.86, 77.53] 变为 [65.45, 78.64]。总体回报排序改善，侧移的估值排序改善有限，正向侧移仍为负相关。完整分组数据保存在 `stage1/value_calibration.json`。

## 30 分钟联合后训练

校准完成后连续联合训练 1,800.89 秒，共 633 次 Actor 更新、10,128 次 Critic 小批优化和 20,742,144 个物理控制步。显存峰值为 6,043 MiB（整卡）和 3,868 MiB（PyTorch 分配），控制吞吐中位数为 11,595 步/秒。没有硬物理容量错误或非有限值。训练中 163 次失败，含 143 次跌倒与 23 次碰撞，两类计数可重叠。Actor 梯度范数为 0.068–0.415，没有触发阈值 1.0 的裁剪。

按 episode 起始参考统计，采样比例为前后 29.84%、侧移 36.08%、偏航 24.10%、静止 9.98%。两个里程碑只保存完整 checkpoint，联合期间参数与奖励设置固定。训练完成后统一使用同一 MJLab 试验协议评测。

Target Critic 对所有下一状态的逐批预测范围为 −290.69 至 82.86，TD(λ) 目标最低为 −95.10。最负的原始预测出现在有碰撞终止的批次，该批最小训练目标为 −26.79。另一个碰撞批次中训练目标本身也出现 −95.10。终止掩码的单元验收通过，批级统计只能判断这些极端值出现的时点，不能把全部低估归因于已终止样本。

| 保存点 | 累计 Actor 更新 | 累计 Critic 小批更新 | 累计控制步 |
| --- | ---: | ---: | ---: |
| 校准完成 | 5,684 | 94,880 | 194,314,240 |
| 联合 15 分钟 | 6,000 | 99,936 | 204,668,928 |
| 联合 30 分钟 | 6,317 | 105,008 | 215,056,384 |

## 原版 MJLab 评测

评测复用 27 个场景、每个场景三次的协议。表中按各稳态指令等权平均目标轴 RMSE。专家指标来自各指令的已验收稳态记录。策略在每段指令的预热之后统计，提前终止后的状态不计入稳态得分。完整周期分数每五个有效控制帧重新匹配参考，再使用原五项加权代价计算。专家切换参考没有对应整段记录，切换视频仅显示两个策略的实测过程。

| 策略 | 前后 RMSE（m/s） | 负侧移 RMSE（m/s） | 正侧移 RMSE（m/s） | 负偏航 RMSE（rad/s） | 正偏航 RMSE（rad/s） | 静止漂移（m） | 提前终止 / 81 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 专家 | 0.0000 | 0.0314 | 0.0338 | 0.0461 | 0.0365 | 0.0000 | — |
| V9 | 0.0036 | 0.0144 | 0.0155 | 0.0336 | 0.0310 | 0.0307 | 0 |
| 原 HAD 270 分钟 | 0.0578 | 0.0561 | 0.0502 | 0.0607 | 0.1388 | 0.2567 | 0 |
| 原 HAD 300 分钟 | 0.0267 | 0.1098 | 0.0516 | 0.0439 | 0.1422 | 0.0148 | 2 |
| 短窗口 +15 分钟 | 0.1060 | 0.0787 | 0.0534 | 0.0560 | 0.1126 | 0.5652 | 0 |
| 短窗口 +30 分钟 | 0.0297 | 0.1205 | 0.0486 | 0.0617 | 0.0798 | 0.0777 | 0 |

关键指令下的实际稳态均速如下。侧移单位为 m/s，偏航为 rad/s。其他指令、目标轴偏差和 RMSE 在 `fixed_command_detail.csv`。

| 指令 | 专家 | V9 | 原 270 分钟 | 原 300 分钟 | +15 分钟 | +30 分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vy −0.20 | −0.205 | −0.204 | −0.177 | −0.175 | −0.177 | −0.131 |
| vy −0.10 | −0.104 | −0.102 | −0.102 | +0.004 | −0.084 | +0.004 |
| vy −0.05 | −0.051 | −0.047 | −0.045 | −0.004 | −0.024 | −0.012 |
| vy +0.05 | +0.050 | +0.049 | +0.051 | +0.033 | +0.022 | +0.032 |
| vy +0.10 | +0.103 | +0.100 | +0.098 | +0.080 | +0.069 | +0.103 |
| vy +0.20 | +0.205 | +0.215 | +0.167 | +0.174 | +0.205 | +0.221 |
| wz −0.40 | −0.400 | −0.407 | −0.317 | −0.432 | −0.386 | −0.380 |
| wz −0.05 | −0.050 | −0.014 | −0.013 | −0.044 | −0.020 | −0.022 |
| wz +0.05 | +0.050 | +0.016 | +0.060 | +0.012 | +0.004 | +0.008 |
| wz +0.40 | +0.400 | +0.406 | +0.132 | +0.260 | +0.311 | +0.313 |

±0.10 m/s 侧移的镜像误差 `|mean(v+) + mean(v−)|` 从约 0.004 增至 0.107 m/s。+0.40 rad/s 偏航明显提速，+0.05 rad/s 偏航接近停止。各档镜像误差见 `signed_velocity_symmetry.csv`。

| 策略 | 侧移旧跟踪分 | 侧移旧加权运动代价 | 偏航旧跟踪分 | 偏航旧加权运动代价 | 侧移 / 偏航接触一致率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 专家 | 0.9492 | 0.0061 | 0.9718 | 0.0232 | 0.994 / 0.952 |
| V9 | 0.8860 | 0.1196 | 0.9319 | 0.0538 | 0.605 / 0.868 |
| 原 HAD 270 分钟 | 0.7714 | 0.2606 | 0.7517 | 0.2749 | 0.466 / 0.627 |
| 原 HAD 300 分钟 | 0.7340 | 0.2772 | 0.7867 | 0.2372 | 0.569 / 0.723 |
| 短窗口 +15 分钟 | 0.7818 | 0.2106 | 0.8097 | 0.1908 | 0.579 / 0.711 |
| 短窗口 +30 分钟 | 0.7719 | 0.2075 | 0.8312 | 0.1701 | 0.575 / 0.713 |

**偏航部分改善。** 相对 270 分钟起点，综合偏航 RMSE 从 0.0997 降到 0.0707 rad/s，腿角误差由 0.140 降到 0.097 rad，按档位计算的专家换撑频率差由 1.612 降到 1.253 Hz。+0.40 rad/s 的专家有 2.94 Hz 换撑，+30 分钟策略为 0 Hz，平均轮底离地约 0.21 mm。偏航旧跟踪分上升、整体抬轮高度更接近专家，同时正偏航的周期性抬轮仍然缺失。

**侧移呈现运动分数与速度精度分离。** +30 分钟旧加权轮腿运动代价降低约 20%，整体接触一致率提高，轮子轴向侧滑从 0.0300 降至 0.0197 m/s，关节二阶差分 RMS 由 61.19 降到 30.29 rad/s²。侧移目标轴 RMSE 从 0.0532 升到 0.0845 m/s，负向贡献了主要退化。平均轮底离地高度为 47.13 mm，专家为 10.12 mm。−0.10 m/s 单档平均离地达 114 mm，换撑为 0 Hz，表现为持续抬轮与速度丢失。侧移横滚 RMS 由 0.057 升到 0.188 rad。平均换撑由 0.198 升到 0.698 Hz，专家为 3.0 Hz，仍存在幅度、时序与稳定性差距。

三个切换场景内两个新权重均完成全部重复。包括稳态后的停止段，+30 分钟有 50/78 次在窗口内满足连续 0.30 秒速度容差，原 270 分钟有 11/78，V9 有 78/78。+30 分钟末段平面速度 RMS 阶段均值为 0.0204 m/s，原 270 分钟为 0.0308 m/s。正式评测在 `stage1/evaluation` 保存逐策略 NPZ、逐试验 CSV、分类、方向、切换和完整窗口评分。对比视频为 `comparison.mp4` 和 `transitions.mp4`，分别为 62.76 秒和 42 秒，均为 1152×272、25 fps、H.264。

### H16 方向与长期实测

以下三组在同一 70 个原始 270 分钟状态上，使用短窗口奖励及相同 0.10 探索噪声。配对扰动从实际前向重算 H16 和后续 220 步，且只在前 16 步施加扰动。

| 阶段 | 解析 vs 实测 H16 | H16 vs 纯 220 步（全部 / 侧移 / 偏航） | bootstrap vs 纯 220 步（全部 / 侧移 / 偏航） | H16 / bootstrap vs 220 步加尾（全部） |
| --- | ---: | --- | --- | --- |
| 迁移前 Critic | 0.719 | 0.214 / −0.307 / 0.009 | −0.010 / −0.312 / 0.008 | 0.199 / −0.012 |
| 6 分钟校准 | 0.769 | 0.196 / 0.246 / 0.084 | 0.031 / −0.179 / 0.096 | 0.181 / 0.012 |
| 联合 +30 分钟 | 0.770 | 0.320 / 0.356 / 0.170 | 0.310 / 0.330 / 0.124 | 0.315 / 0.303 |

联合训练后的局部目标与长回报方向在这批状态上更一致，偏航方向相关仍弱。正侧移的长回报加尾价值排序由校准后的 −0.415 变为 −0.004，负侧移由 0.348 变为 0.544。该对拍固定了起点，反映训练分布附近的局部价值敏感度。站姿起步的 MJLab 评测同时看到负侧移速度退化，触发第二阶段条件。

## 64 步 Critic 工程试验

试验以校准后的 checkpoint 为起点，其 Actor 与原 270 分钟 checkpoint 逐元素相同。可选参数 `--critic-return-steps 64` 保留 16 步 Actor 目标和终点价值梯度。针对这 16 个价值起点，额外用同一更新前 Actor、相同探索设置推进 63 个无梯度真实物理步，每个起点都有最多 64 个实际奖励可用。

\[
G_t^{(64)} = \sum_{i=0}^{63}\gamma^i r_{t+i} + \gamma^{64}\bar V(s_{t+64}).
\]

失败终止当步累计最后的奖励，尾部价值为零。时限截断当步用 reset 前状态 bootstrap，后续 episode 的奖励不进入该目标。边界后开始的其它价值样本使用各自的真实新状态。用直接向前累加的独立计算核对 16 个起点，人工布置失败、时限、两者同时成立和无边界四种情形，最大误差为 2.84e−13。

两组冻结 Actor 的试验分别使用原 TD(λ) 和 64 步实际回报，各 32 个训练 batch、512 次 Critic 小批优化。比较保持起点、Actor、奖励、更新次数及探索分布一致。64 步组每个 batch 额外推进真实物理，产生更多控制步。另用两个 H16 联合更新对拍长 Critic 路径与原 Actor 反向链路。根据 140 个起点的实测价值和 70 个起点的配对 H16 / 220 步方向对拍，判断是否开展额外的联合后训练。

| 冻结 Actor 方案 | 实际控制步 | 本阶段耗时 | 纯 220 步总体价值 MAE | 总体相关（纯回报 / 加共同尾值） |
| --- | ---: | ---: | ---: | --- |
| 校准后起点 | — | — | 5.032 | 0.564 / 0.591 |
| TD(λ) 继续校准 | 1,048,576 | 56.66 s | 4.992 | 0.584 / 0.610 |
| 64 步继续校准 | 5,177,344 | 225.21 s | 4.920 | 0.664 / 0.688 |

64 步总体估值改善，但纯 220 步侧移 MAE 从 6.084 升到 6.292，侧移相关从 −0.033 升到 0.019，正向侧移仍为 −0.894。偏航的纯回报相关从 0.116 增至 0.159，MAE 从 4.579 升至 4.705。加同一个尾值后，侧移和偏航 MAE 分别从 2.633 降到 2.407、从 4.230 降到 3.907。价值标量和方向证据分别看待。

| Critic | 侧移 H16 / 真 220 步 | 侧移 bootstrap / 真 220 步 | 偏航 H16 / 真 220 步 | 偏航 bootstrap / 真 220 步 |
| --- | --- | --- | --- | --- |
| 校准后起点 | 0.246 / 0.271 | −0.179 / −0.213 | 0.084 / 0.025 | 0.096 / 0.051 |
| TD(λ) 继续校准 | 0.081 / 0.081 | −0.419 / −0.431 | 0.049 / 0.020 | 0.084 / 0.064 |
| 64 步继续校准 | −0.156 / −0.181 | −0.319 / −0.355 | 0.244 / 0.251 | 0.228 / 0.235 |

各单元格为余弦，前者用纯 220 步实际回报，后者加尾端价值。64 步组的侧移解析与实测 H16 余弦为 0.954，但 H16 目标与纯长期回报余弦为 −0.156。偏航受益于更长价值目标，侧移依然缺少可靠的长期优化方向。两个长 Critic 联合工程更新的 Actor 梯度范数为 0.435 和 0.412，全程硬物理错误为零。两个更新实际推进 323,584 个物理控制步，整卡峰值 6,004 MiB。

**判定。** 最近 16 帧恢复了真实轮腿运动梯度，原完整周期评分也证实部分运动追踪改善。偏航整体获益，负侧移和低速正偏航仍失去部分原有速度能力。第二阶段的 64 步价值试验已执行，总体估值上升伴随侧移优化方向变差，因此保留工程入口和试验结果，本轮未追加第二次 30 分钟联合训练。正式留档的两个新权重分别适用于比较早期和最终变化。需要优先保留负侧移能力时，以原 270 分钟权重作为后续起点。

## 复现命令

从仓库根目录执行。下列命令选择新的复现目录。官方结果存放于 `runs/go2w_had_recent_20261230/stage1`。

```bash
REPO="$PWD"
WORKSPACE="$(realpath ..)"
HAD="$WORKSPACE/research/go2w_had"
REF="$WORKSPACE/go2w-supermimic-reference"
BANK="$WORKSPACE/supermimic-target/data/go2w_motion_bank"
SOURCE="$WORKSPACE/runs/go2w_had_omni_20261230_0330"
RESTART="$SOURCE/training/checkpoint_16200s.pt"
OUT="$WORKSPACE/runs/go2w_had_recent_replay"
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
SCRIPTS="$REPO/docs/experiments/go2w_had_native/diagnostics/scripts"
HAD_PY="$HAD/modern-venv/bin/python"
CFG=tools/go2w_had/config/omni_recent_h16.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl MPLBACKEND=Agg
export PYTHONPATH="$REPO:$HAD/pr1535:$REF"
mkdir -p "$OUT"

"$HAD_PY" -m tools.go2w_had.validate_recent --motion-bank "$BANK" --output "$OUT/acceptance.json"
"$HAD_PY" "$SCRIPTS/critic_gradient.py" --checkpoint "$RESTART" --bank "$BANK" \
  --motion-reward-window 16 --minutes 270 --output "$OUT/gradient"
"$HAD_PY" -u -m tools.go2w_had.train --config "$CFG" --motion-bank "$BANK" \
  --migrate-reward-from "$RESTART" --calibrate-seconds 360 --output "$OUT/training"
"$HAD_PY" "$SCRIPTS/value_calibration.py" --motion-bank "$BANK" --before "$RESTART" \
  --after "$OUT/training/checkpoint_calibrated.pt" --output "$OUT/value_calibration.json"
"$HAD_PY" -u -m tools.go2w_had.train --config "$CFG" --motion-bank "$BANK" \
  --resume "$OUT/training/checkpoint_calibrated.pt" --output "$OUT/training"
```

若在联合训练中途恢复，改用同目录中最后保存的里程碑。例如用 `--resume "$OUT/training/checkpoint_00900s.pt"` 完成剩余 15 分钟。普通续训会核对奖励及算法配置。迁移命令重置本次试验时间并记录源 checkpoint 和累计步数。

```bash
export PYTHONPATH="$REPO:$REF"
EVAL="$OUT/evaluation"
BASE="$SOURCE/evaluation"
for seconds in 00900 01800; do
  label="$(printf 'recent_%03d' "$((10#$seconds / 60))")"
  "$STOCK" -m tools.go2w_had.evaluate policy --motion-bank "$BANK" \
    --checkpoint "$OUT/training/checkpoint_${seconds}s.pt" --label "$label" --output "$EVAL/$label"
done
COMPARE=("$BASE/v9" "$BASE/had_270" "$BASE/had_300" "$EVAL/recent_015" "$EVAL/recent_030")
"$STOCK" -m tools.go2w_had.evaluate compare "${COMPARE[@]}" --motion-bank "$BANK" \
  --output "$EVAL/comparison"
"$STOCK" "$SCRIPTS/score_full_windows.py" "${COMPARE[@]}" --motion-bank "$BANK" \
  --output "$EVAL/comparison"
"$STOCK" -m tools.go2w_had.plot --metrics "$OUT/training/metrics.jsonl" \
  --output "$EVAL/training_curves.png"
"$STOCK" -m tools.go2w_had.plot --metrics "$OUT/training/calibration_metrics.jsonl" \
  --output "$EVAL/calibration_curves.png"
RENDER=(--motion-bank "$BANK" --visual-model "$REF/go2w_supermimic/robot/model/go2w.xml"
  --v9 "$BASE/v9" --had "$EVAL/recent_030" --had-title "HAD +30 min | MJLab")
"$STOCK" -m tools.go2w_had.render "${RENDER[@]}" \
  --command 0 -0.20 0 --command 0 -0.10 0 --command 0 -0.05 0 \
  --command 0 0.05 0 --command 0 0.10 0 --command 0 0.20 0 \
  --command 0 0 -0.40 --command 0 0 -0.05 --command 0 0 0.05 --command 0 0 0.40 \
  --command -0.50 0 0 --command 0.50 0 0 --command 0 0 0 \
  --output "$EVAL/comparison.mp4"
"$STOCK" -m tools.go2w_had.render "${RENDER[@]}" \
  --case start_change_direction --case speed_changes --case change_motion_type \
  --output "$EVAL/transitions.mp4"

export PYTHONPATH="$REPO:$HAD/pr1535:$REF"
for pair in "270:$RESTART" "0:$OUT/training/checkpoint_calibrated.pt" \
    "30:$OUT/training/checkpoint_01800s.pt"; do
  "$HAD_PY" "$SCRIPTS/critic_gradient.py" --checkpoint "${pair#*:}" --states-from "$RESTART" \
    --motion-reward-window 16 --bank "$BANK" --noise 0.10 --minutes "${pair%%:*}" \
    --output "$OUT/value_directions"
done
```

64 步工程试验和 TD(λ) 对照使用相同的已校准 Actor。联合入口的 `--phase-updates 2` 只用于工程验收，正式 30 分钟预算配置仍是 `omni_recent_h16.json`。

```bash
CAL="$OUT/training/checkpoint_calibrated.pt"
PROBE="$OUT/stage2_probe"
mkdir -p "$PROBE"
"$HAD_PY" -u -m tools.go2w_had.train --config "$CFG" --motion-bank "$BANK" \
  --migrate-value-from "$CAL" --critic-return-steps 64 --calibrate-seconds 600 \
  --phase-updates 32 --output "$PROBE/return64"
"$HAD_PY" -u -m tools.go2w_had.train --config "$CFG" --motion-bank "$BANK" \
  --resume "$CAL" --calibrate-seconds 600 --phase-updates 32 --output "$PROBE/td_control"
"$HAD_PY" -u -m tools.go2w_had.train --config "$CFG" --motion-bank "$BANK" \
  --resume "$PROBE/return64/checkpoint_calibrated.pt" --critic-return-steps 64 \
  --phase-updates 2 --output "$PROBE/joint_smoke"
for mode in return64 td_control; do
  CKPT="$PROBE/$mode/checkpoint_calibrated.pt"
  "$HAD_PY" "$SCRIPTS/value_calibration.py" --motion-bank "$BANK" --before "$CAL" \
    --after "$CKPT" --states-from "$RESTART" --output "$PROBE/value_$mode.json"
  "$HAD_PY" "$SCRIPTS/critic_gradient.py" --checkpoint "$CKPT" --states-from "$RESTART" \
    --bank "$BANK" --noise 0.10 --minutes 0 --output "$PROBE/$mode/directions"
done
```
