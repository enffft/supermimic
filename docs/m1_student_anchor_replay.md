# M1 Student 固定历史 Anchor Replay 续训实验

实验目录为 `logs/m1_multiball/student_anchor_replay_20261222_152137/`，Git 基线 `ee2bf99`。本轮从历史 Best5220 完整恢复，比较现有 Phase-aware Replay 与额外保留 20% 固定历史样本的训练。两路各完成 131 Block。

**结果未达到正式续训验收标准。** Anchor 改善了历史 Replay 上的固定输入误差和 latent 保持指标，但完整出生成功从 12/16 降至 4/16，对照组为 9/16。主要下降发生在抓取和后续球任务。按预定停止条件结束本轮，不追加 60–120 分钟预算。当前推荐策略仍为历史 Best5220。

## 1. 实际训练合同

- Teacher 为 `logs/m1_multiball/tracking_only_reward.yhbSXyol/C/final/teacher.pt`，SHA256 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`。
- 完整源状态为 `logs/m1_multiball/student_dagger_formal_20261221_144416/train/checkpoint_00005220/state.pt`，SHA256 `d2bb8bff64ad3b26247ed0a2e9d3abf1ee9cfee0dc0f23960b1c543bf6ee81bf`。
- Controller 为 `logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt`，原 Motion Bank 为 `logs/m1_multiball/student_bc.VE5O70DU/demos`，原 RSI 为 `logs/m1_multiball/student_dagger_formal_20261221_144416/pool`。

两组通过原 Teacher、Controller、网络及动作归一化合同、reference 文件哈希与 RSI 合同检查。完整恢复 Encoder、Jaw、AdamW 矩、原 Replay、物理 qpos/qvel、控制与实际动作历史、Gate、参考时钟、RSI 与困难统计、RNG 及累计计数。保留 1024 env、8 采集步、4×2048 更新、容量 131072、recent=.5、LR=3e-4、latent=.1、自主 jaw、Teacher 执行比例 0、RSI 30/30/40、困难衰减 .995、原 PD 及辅助抓取协议。严重偏离阈值 XY .35 m、姿态 .75 rad、TCP .30 m 持续 20 步。两路训练各冻结并校验相同 Teacher 和 Decoder，起点 Encoder/Jaw 与源 checkpoint 逐张量相同。

## 2. Anchor 实现与恢复

`student_dagger.py::AnchorReplay` 从已恢复的 ring 有效行创建独立 CPU 张量副本，固定 131072 条。原 checkpoint 中十个真实字段逐元素一致，包括 history、task、command、teacher_latent、teacher_motion、executed_motor、teacher_executed、clip、frame、source。缺失的 phase、target、event_offsets 分别使用 -1、-1、INT_MIN，三个操作窗口均为 false。原 Replay 的有效性由采集协议保证，包含可监督的偏离和有限终止状态。

`DaggerReplay.sample` 按完整 batch 计算专项配额，先选专项候选，扣除实际选中的专项与 Anchor 配额后分配近期/全池普通样本。保留原专项重复帧反频率权重、专项无放回及两专项互斥，候选不足回退普通采样。Anchor 使用均匀有放回 CPU 索引，附加训练内部来源 mask。混合 batch 仍按原总 Loss 聚合，anchor_loss 与 online_loss 仅为诊断。

| 2048 batch 来源 | A | B |
|---|---:|---:|
| 普通 Online | 1741 | 1331 |
| 抓取专项 | 205 | 205 |
| 抬升/释放专项 | 102 | 102 |
| Anchor | 0 | 410 |
| 合计 | 2048 | 2048 |

新增 CLI `--anchor-fraction` 默认 0，`--anchor-init-from-resume` 显式从历史完整恢复创建。训练合同保留 collection_contract=3，并新增 anchor_fraction，旧缺省值兼容为 0。原 collection_contract 2→3 的兼容迁移保留。启用 Anchor 后续恢复要求相同分数、原 manifest 及文件哈希、Teacher/参考/RSI identity 与字段形状。固定池只写一次，后续状态记录文件引用及已存在的 sampler RNG。文件缺失或哈希错误时抛出异常。恢复同一 Anchor 实验的相同开发布局时保留此前 Best 对应完整状态引用。

实际 Anchor 张量占用 480772096 bytes（458.50 MiB），SHA256 `b615a9448fcd88c59dc06a47e0963476bc32fb431b3ad29f4a2b04515081e033`。结束时重新计算文件哈希与源完整 checkpoint 哈希，逐字段确认 Anchor 与初始有效 Replay 一致，所有迁移 metadata 为规定缺省值。Block5220 和5351 引用同一个 manifest。在线 ring 已写入 1,073,152 条新有效数据，相当于完整覆盖 8 次以上。

[采样实现](../src/supermimic/sugarv2/student_dagger.py) · [训练恢复](../src/supermimic/sugarv2/student_dagger_train.py) · [Manifest](results/m1_student_anchor_replay/anchor_manifest.json) · [实际完整性校验](results/m1_student_anchor_replay/integrity.json)

## 3. 回归测试与物理 smoke

28 项定向回归全部通过。新增测试覆盖禁用 Anchor 时原采样及 RNG 序列、独立张量复制、三次完整覆盖、2048 配额、专项不足、旧 metadata、安全文件恢复、随机采样复现、Teacher/Motion Bank 身份和数据哈希错误。真实小批物理入口测试从创建 checkpoint、普通恢复、Anchor 初始化到 Anchor 再恢复，执行原物理采集和 AdamW 更新，核对原固定数据引用及累计步数。两次 1024 env 正式短程对照也通过所有冻结参数检查，并完成初始与末期 checkpoint 保存。

[回归测试](../tests/test_m1_student_dagger.py) · [测试日志](results/m1_student_anchor_replay/tests.log)

## 4. 131 Block 对照结果

固定 seed 731 的 16 场 validation（1–4 球各四场）完整出生、自主夹爪、真实辅助条件。每组 131 Block、524 次更新、1,073,152 个有效转移，零无效转移、零数值失败、零跌倒。起点两组逐场评估一致。

| 指标 | Best5220 | A Phase-aware | B Phase-aware+Anchor |
|---|---:|---:|---:|
| 完整任务成功 /16 | 12 | 9 | 4 |
| 投放球数 | 26 | 25 | 12 |
| 首球捕获 /16 | 14 | 11 | 7 |
| 首球抬升 /16 | 14 | 11 | 7 |
| 首球投放 /16 | 14 | 11 | 7 |
| 首球抬升后投放 | 14/14 | 11/11 | 7/7 |
| 抓取等待超时 | 4 | 7 | 12 |
| 掉球 / 跌倒 / 严重偏离 | 0/0/0 | 0/0/0 | 0/0/0 |
| TCP RMSE mm | 38.10 | 40.41 | 45.74 |
| 底盘 XY RMSE mm | 33.76 | 29.47 | 34.19 |
| 腿 RMSE rad | .05601 | .05537 | .04810 |
| 臂 RMSE rad | .01585 | .01806 | .01619 |

Group A 精确复现此前阶段感知 B 组的 9/16、25 球、抓取窗口 Action MSE .00021914。Group B 的退化表现为更多抓取等待超时，已抬升后的首球运输及投放在本组仍成功。后续球逐球统计如下。

| 球序 | A 到达/捕获/投放 | B 到达/捕获/投放 |
|---|---|---|
| 1 | 16/11/11 | 16/7/7 |
| 2 | 8/7/7 | 4/3/3 |
| 3 | 5/4/4 | 2/2/2 |
| 4 | 3/3/3 | 2/0/0 |

A 多球首投后 6/8 完成全部任务，B 为 1/4。已获得的持球能力在本轮成功抓取样本中仍可见，操作串联表现明显下降。

![短程闭环曲线](results/m1_student_anchor_replay/evaluation_curves.png)

## 5. 采样与监督数据显示

每批抓取与抬升/释放专项均满足 205、102 配额，B 每批固定历史样本 410（20.0195%），平均唯一历史行 409.41。专项类别与实际采样阶段是两个不同统计量。历史阶段无法可靠恢复，因此 Anchor 样本全部列为 unknown。

| 实际 SGD phase % | A | B |
|---|---:|---:|
| Unknown | 2.42 | 21.88 |
| 接近 | 19.29 | 16.57 |
| 转向 | 10.62 | 8.18 |
| 抓取 | 4.23 | 4.14 |
| 抬升 | .66 | .60 |
| 运输 | 19.12 | 14.82 |
| 对准 | 32.65 | 25.18 |
| 投放 | .71 | .61 |
| 撤离 | 10.30 | 8.02 |

A/B 在线采集的抓取窗口有效转移分别为 29978/32289，TCP 45mm 半径通过 17398/17777（58.04%/55.06%），半径、夹缝与闭合同时满足 427/428（1.42%/1.33%）。这些混合 RSI 训练状态统计与完整出生统计口径不同。

| 训练均值 | A | B |
|---|---:|---:|
| Action Loss | .00056895 | .00055401 |
| Latent Loss | .01957735 | .01928521 |
| Jaw Loss | .00009217 | .00010436 |
| Online total Loss | .00261885 | .00253447 |
| Anchor total Loss | — | .00279634 |
| 梯度范数均值 | .00849 | .00797 |
| 梯度范数最大值 | .05460 | .04427 |
| 梯度裁剪次数 | 0 | 0 |
| Encoder 相对 L2 漂移 | 7.46% | 7.23% |
| Jaw Head 相对 L2 漂移 | 6.30% | 6.76% |
| AdamW 实际 LR | .0003 | .0003 |

### 性能

| 短训完整数据流均值 | A | B |
|---|---:|---:|
| Physics steps/s | 31130 | 31116 |
| End-to-end valid steps/s | 15891 | 15737 |
| GPU updates/s（含采样及日志） | 56.96 | 53.10 |
| 单 batch 采样耗时 ms | 13.39 | 14.55 |
| RSS MiB | 7425.6 | 8055.1 |
| Peak CUDA allocation MiB | 84.78 | 84.79 |

新增固定池常驻约 458.5 MiB CPU 张量，实测运行平均 RSS 增加约 629 MiB，GPU 峰值几乎一致。端到端吞吐量下降约 1%。实际采集及优化过程正常。

## 6. 固定输入回归与解释

固定输入历史 ring 按原参考事件重构窗口，仅用于同输入回归，未用于 Anchor 元数据或专项类别构建。独立验证输入复用上一轮蒸馏机制审计的真实物理状态，排除训练 RSI，使用已保存的旧 C Teacher 标签。前者抓取/抬升/运输对准/释放分别为 5135/4134/80283/3212 样本，后者对应真实 phase 样本数 330/80/4821/34。独立输入仅用于诊断。下表列出 Action MSE（×10⁴）。

| 数据及阶段 | 起点 | A | B |
|---|---:|---:|---:|
| 历史 ring 抓取 | 2.1457 | 2.1914 | 2.0658 |
| 历史 ring 抬升 | 1.7222 | 1.7871 | 1.7407 |
| 历史 ring 运输/对准 | 6.3074 | 6.5175 | 6.3272 |
| 历史 ring 释放 | 2.6514 | 2.7094 | 2.7113 |
| 独立 validation 抓取 | 14.8991 | 14.5649 | 15.1680 |
| 独立 validation 抬升 | 6.4768 | 6.7310 | 5.3072 |
| 独立 validation 运输/对准 | 11.5251 | 11.7017 | 11.5386 |
| 独立 validation 释放 | 4.7080 | 5.1033 | 5.0443 |

历史抓取 latent MSE 起点/A/B 为 .006689/.006953/.006652，jaw MSE 为 .00038177/.00039367/.00037450。B 历史抓取 latent 输出漂移 MSE .001042，低于 A 的 .001292。独立验证抓取 latent MSE 为 .030106/.028727/.030616，B 的 jaw MSE 虽降低至 .001219（A .002018），但运动 MSE 略高，抓取阶段 Encoder 输出漂移也更大（B .002899、A .002703）。完整分项 Loss、输出漂移、参数变化及样本数量见 [汇总 JSON](results/m1_student_anchor_replay/summary.json)。

**已确认事实。** 固定历史经验保留改善了大部分历史窗口固定输入误差，20% Anchor 的本次闭环结果却较现有 Phase-aware 退化更明显。抓取超时是直接失败条件，已抬升后的持球和投放仍成功。

**有证据支持的推测。** 固定历史样本在状态分布变化后可能减少对近期实际纠偏状态的适配，尤其是抓取几何和运动时序附近。Anchor 来源只是最近 16 个历史采集 Block，未覆盖整个学习过程。两组在线行为和数据自然分化，不能仅凭一次对照将全部差异归因于遗忘或某个具体采样阶段。是否存在更合适的历史状态选择或配比尚未知。

**验收决定。** B 仅 4/16、12 球、7/16 首球捕获，未满足成功 ≥11、投放 ≥25 及捕获抬升不低于 A 的门禁，也未达到允许有限延长的 9–10/16 条件。本轮正式训练曲线与新增历史保留基准复测均无实际运行。仍使用历史 Best5220 的 69/100 完整成功、167/250 投放作为推荐策略的既有基准。当前实验没有获得进一步提高多球能力的证据。

## 7. 权重、复现与归档

两组的 Best 都是 Block5220，Final 都为 Block5351。原成功实验保持独立路径。新增各模型与完整状态分别位于：

- A `logs/m1_multiball/student_anchor_replay_20261222_152137/group_A/{best.pt,final.pt,best_state/state.pt,latest/state.pt}`
- B `logs/m1_multiball/student_anchor_replay_20261222_152137/group_B/{best.pt,final.pt,best_state/state.pt,latest/state.pt}`
- B 固定池 `logs/m1_multiball/student_anchor_replay_20261222_152137/group_B/anchor_replay.pt` 及 `anchor_manifest.json`

实际短程命令保存在实验目录的 `run_short.sh`，同时归档。复现时可将该脚本复制至独立新实验目录执行。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="logs/m1_multiball/student_anchor_recheck_$(date +%Y%m%d_%H%M%S)"
mkdir "$out"
cp docs/results/m1_student_anchor_replay/run_short.sh "$out/"
bash "$out/run_short.sh"
python scripts/summarize_m1_anchor_replay.py \
  --run "$out" --include-best --output "$out/analysis"
```

归档保存逐场评估、两组全部采集/优化日志（gzip）、完整性校验、Anchor manifest、固定输入误差与曲线。完整权重和训练数据保存在独立实验目录。后续恢复 B 时保留 `--anchor-fraction 0.20` 并省略 `--anchor-init-from-resume`，从 `group_B/latest/state.pt` 恢复并读取原固定池。正式续训需要新的验收决策，本轮已结束。

[原始短训脚本](results/m1_student_anchor_replay/run_short.sh) · [Group A 末期](results/m1_student_anchor_replay/group_A_eval_5351.json) · [Group B 末期](results/m1_student_anchor_replay/group_B_eval_5351.json) · [汇总脚本](../scripts/summarize_m1_anchor_replay.py)
