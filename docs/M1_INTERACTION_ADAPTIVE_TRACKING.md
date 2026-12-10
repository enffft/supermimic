# CoMotive M1 交互与速度跟踪续训

开启持球辅助的 20 个独立场景中，最终权重将双指触球提高到 11/20，完整的接触门控通过 1/20。真实抓取、辅助介入和投放均为 0/20。相同参考帧上的 yaw rate RMSE 降低约 32%，轮心与 TCP 位置 RMSE 上升。 [配对数据](../results/m1_interaction_adaptive_tracking/comparison.json) · [抓取曲线](../results/m1_interaction_adaptive_tracking/grasp_interaction.png)

## 速度与交互奖励

3D 命令由已有参考的最终机身姿态和世界线、角速度推导。平面线速度沿参考机身的水平前向和横向投影。设 $f$ 为完整机身旋转后的世界前向，$\omega$ 为世界角速度，则 yaw rate 为

$$
\dot\psi = \omega_z-\frac{f_z(f_x\omega_x+f_y\omega_y)}{f_x^2+f_y^2}.
$$

真实状态、World Model 预测状态和配对评估都使用相同的计算。Motion Bank 加载或增库时批量重建 packed COMMAND，已有 500 条参考和运动文件继续使用。参考文件原始 nominal 命令仍可供旧 checkpoint 回放。平面速度和 yaw rate 分别以权重 0.7、0.5 和尺度 0.20 m/s、0.25 rad/s 计入指数奖励。原有机身位置、姿态及轮速奖励维持原尺度。 [速度定义](../src/supermimic/sugarv2/dynamic_control.py) · [配置](../configs/m1_supermimic_interaction_aligned.yaml)

本轮借鉴 SUGAR Refiner 的物体相对空间跟踪。实际和参考各用自己的 TCP 姿态，将对应的球心减 TCP 向量变换到各自 Tool Frame，再以 0.10 m 尺度比较，权重 1.0。该项覆盖首球接近、闭爪、运输、释放和后续各球。导出参考的 grasp-center quaternion 与仿真 Piper-X tool link 使用相同轴和 wxyz 顺序。参考中的抓取中心是同一工具上的平移点。 [奖励实现](../src/supermimic/sugarv2/dynamic_reference.py) · [SUGAR 奖励源码](https://github.com/tianshuwu/SUGAR/blob/main/source/sugar_rl/sugar_rl/tasks/locomanip/mdp/rewards.py)

上一版对齐项比较的是球和 TCP 各自绝对轨迹误差的差。本轮直接用实际 TCP 到当前球心的距离，在抓前 1 秒到参考释放之间按 0.045 m 尺度和权重 2.0 打分。双指接触权重由 1.4 增至 3.0。闭爪和等待时与参考 attached 区间取并集，以同一个接触项计分。真实释放后停止对抓持接触计分。原绝对 TCP 跟踪权重 1.2 和尺度 0.09 m，球轨迹、夹爪状态跟踪、四轮轮心、动作正则和事件项沿用已有定义。可配置项计入后，正奖励上界从 22.7 增至 26.8，折扣 0.99 下 Critic bootstrap 上界为 2680。 [打分与想象](../src/supermimic/sugarv2/dynamic_learning.py)

## 夹爪动作与参考时钟

夹爪只对最后一维使用当前参考开度。$q_{\rm cmd}=\operatorname{clip}(q_{\rm ref}+0.015\tanh(u),0,0.05)$ 中的量均为单指滑动位置。裁剪后换算回原执行动作 $a=2q_{\rm cmd}/0.05-1$。物理控制、Replay、World Model、释放判定、持球辅助、上一动作和动作正则读取同一个执行语义。腿、轮、机械臂继续使用原 22 路直出动作。AR(1) 真实采样维持 $\rho=0.95$、$\sigma=0.12$，在 tanh 前加到 logits。想象和回放按确定性策略执行。 [动作映射](../src/supermimic/sugarv2/dynamic_control.py)

在 grasp_end 检查连续 12 步双指接触、中心距离小于 45 mm 和相对速度小于 0.35 m/s。尚未满足时，参考停在 grasp_end，前瞻窗口压到当前帧，命令、参考机身速度和轮速归零。原有位置目标与各项奖励继续参与。稳定接触后推进到 lift，只有实际球心相对初始位置抬高至少 35 mm 并继续满足有效持球门槛才切入 PLACE 和计数真实抓取。已经越过 grasp_end 的时钟持续向前，物理抓取后的持球辅助按原逻辑仍受执行夹爪开度和释放门槛约束。 [时钟和事件](../src/supermimic/sugarv2/dynamic_reference.py) · [物理辅助](../src/supermimic/sugarv2/dynamic_unilab.py)

3 秒用真实或想象的 150 控制步计时。接触刚好在最后一步满足时允许恢复。后续 safe_lift 及投放继续沿用各自 50 帧门槛，发生失稳仍结束，正常换球清理当前任务 Gate 后接续下一球。RSI 和出生扰动保持原比例和范围。真实采样与 imagination 共用时钟推进，并按相同 successor reference frame 打分。每块记录等待进入、恢复、超时、恢复后抬升、结束等待的秒数、四路夹爪量和 raw logit。 [时钟测试](../tests/test_m1_supermimic_alignment.py)

## 恢复与上线前验证

续训起点是第 382 块、第 1,829 个学习周期、累计 18,776,064 个控制步的 aligned v3 checkpoint。Replay credit 4.6，已完成 WM 预热。500 个参考 ID 和动作包络全部继承。Motion Bank 已达既定上限，在线任务配置照常保留。Checkpoint 保存的 next seed 为 410510，读到上一轮日志最后两个已耗用的 seed 后恢复到 410512。持球辅助继承为开启。 [起点与预检](../results/m1_interaction_adaptive_tracking/preflight.json)

用显式标志 --allow-interaction-migration 从轮足 v2 奖励版本迁移。新的策略合同记录速度来源、夹爪映射和时钟版本。只清零最后一层夹爪对应的 weight 和 bias 行及 Adam 一阶、二阶动量，保留共享 Adam step。零更新实测其余输出逐位一致，Encoder、WM、Critic、其他优化器状态、累计计数完全一致。旧权重按 nominal 速度、原直出夹爪和 safe_lift 时钟重测，和上一轮归档的逐帧物理状态、接触及参考帧逐位一致。新版本恢复会读取已学的夹爪行。 [迁移](../src/supermimic/sugarv2/dynamic_train.py) · [输出行初始化](../src/supermimic/sugarv2/dynamic_actions.py)

30 项测试覆盖 Heading Frame 速度等变性和非零 roll/pitch 下的 yaw 导数、Tool Frame 相对奖励、冻结和恢复、等到边界接触、真实抬升与多球 handoff、旧版本迁移以及四轮 FK 和 AR(1)。用受控 canonical World Model 分别验证平面速度、yaw rate、相对位置和夹爪奖励可以向 Actor 反传。32 环境 CPU smoke 实际完成 6 次 WM、2 次 Actor、4 次 Critic 更新。512 环境 CUDA smoke 按正式有效批量完成 80 次 WM、8 次 Actor、160 次 Critic 更新，reserved 显存峰值 2,934 MiB。两套输出均与正式实验隔离。 [测试](../tests/test_m1_supermimic_alignment.py) · [Smoke 数据](../results/m1_interaction_adaptive_tracking/preflight.json)

用 MuJoCo 验证了独立库的 60 个姿态，实际 tool link 与导出 TCP 的四元数最大测地角误差为 $9.1\times10^{-7}$ rad。零更新迁移后的物理探针从接触前 6 帧开始，抵达 grasp_end 后停止参考推进，在随后 150 个物理控制步超时。冻结期间的目标速度始终为零。回放所记录的执行动作反算夹爪目标与映射目标的最大差约 2 nm。 [物理预检](../results/m1_interaction_adaptive_tracking/preflight.json)

## 正式训练及结果

训练在 RTX 4070 SUPER 上使用 2,048 个环境，实际用时 3,603.48 秒（60.06 分钟），新增 101 个采集块和 4,964,352 个控制步。最终第 483 块累计 23,740,416 步、2,318 学习周期。增加 4,890 次 WM、489 次 Actor 和 9,780 次 Critic 更新，累计实际及有效 Replay Ratio 分别为 16.00×、15.89×。参考库保持原顺序的 500 条。 [训练记录与 checkpoint 哈希](../results/m1_interaction_adaptive_tracking/training.json)

训练采样在 7,895 个结束回合中记录 0 次失稳、804 次真实抬升抓取，以及随后 804 次辅助介入、141 次辅助释放和 468 次辅助掉球。出现 107 次物理投放事件，最终任务成功 60 回合。训练保留 RSI 和探索。等待累计进入 8,624 次，稳定接触恢复 2,143 次、等待超时 6,013 次，恢复后实际抬升成功 804 次。已结束等待平均 2.27 秒、中位 3.00 秒。 [训练交互统计](../results/m1_interaction_adaptive_tracking/training.json)

| 训练指标 | 首 10 块均值 | 末 10 块均值 |
| --- | ---: | ---: |
| vx / vy MAE m/s | 0.0635 / 0.0567 | 0.0650 / 0.0578 |
| yaw rate MAE rad/s | 0.2811 | 0.1928 |
| 线速度 / yaw rate 奖励 | 0.545 / 0.236 | 0.540 / 0.313 |
| 相对位置 / 实际球心对齐 / 双指接触奖励 | 0.295 / 0.094 / 0.008 | 0.411 / 0.241 / 0.325 |
| TCP–球心均距 / Tool Frame 相对位置误差 m | 1.115 / 0.176 | 0.715 / 0.194 |
| 夹爪参考 / residual / 目标 / 实际 mm | 47.71 / −1.02 / 46.41 / 46.39 | 41.70 / −5.67 / 35.76 / 36.15 |
| 夹爪 raw logit 均值 | −0.071 | −0.927 |
| 四轮位置 RMSE m | 0.0564 | 0.0911 |
| Actor loss / 梯度范数 | −529.02 / 277.15 | −504.87 / 380.11 |
| Critic loss / 预测价值 | 110.43 / 522.13 | 649.90 / 509.79 |
| WM loss / 梯度范数 | 0.00793 / 1.090 | 0.01456 / 1.017 |

端到端从上一轮的 1,501 降到 1,378 步/秒，Actor 更新平均从 3.665 增至 3.906 秒，WM 更新从 0.273 增至 0.299 秒。这些用时来自完整训练，包含新增计算和不同的物理、Replay 数据分布。训练显存峰值为 3,196 MiB CUDA reserved，显卡监测峰值 4,019 MiB、53°C，可用主机内存最低约 3.30 GiB。 [训练性能](../results/m1_interaction_adaptive_tracking/training.json)

## 独立配对评估

主评估对旧、新版本均开启持球辅助，从同一批 20 场出生状态开始，关闭探索及 RSI。物理预算上限为 14,000 步，各场均在预算内结束。旧版执行 7.70–12.68 秒，新版执行 9.48–14.46 秒。旧版 20 场结束于 safe_lift 超时；新版 19 场结束于 grasp_end 超时，1 场推进至 safe_lift 后超时。两份权重的开关辅助对照中，逐帧物理状态、参考帧、接触和执行开度均逐位一致。 [开启辅助基线](../results/m1_interaction_adaptive_tracking/evaluation_before.json) · [开启辅助续训后](../results/m1_interaction_adaptive_tracking/evaluation_after.json) · [关闭辅助续训后](../results/m1_interaction_adaptive_tracking/evaluation_after_unassisted.json)

| 指标 | 210 分钟，第 382 块 | 270 分钟，第 483 块 |
| --- | ---: | ---: |
| 机身 XY RMSE cm | 5.87 | 8.00 |
| 机身 yaw RMSE rad | 0.1174 | 0.0725 |
| Heading Frame 平面速度 RMSE m/s | 0.0542 | 0.0514 |
| 历史世界系 3D 线速度 RMSE m/s | 0.0615 | 0.0767 |
| yaw rate RMSE rad/s | 0.2783 | 0.1807 |
| 四轮轮心 RMSE cm | 4.86 | 8.44 |
| TCP RMSE cm | 2.22 | 3.16 |
| TCP 最近球心距离中位数 mm | 7.51 | 17.66 |
| 任一夹指触球 / 双指触球场景 | 5 / 0 | 20 / 11 |
| 真实抓取 / 辅助介入 / 投放 / 失稳 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

9,604 个共享的常规跟踪参考帧上，yaw rate RMSE 从 0.2953 降到 0.1998 rad/s，yaw 从 0.1237 降到 0.0779 rad。机身 XY 从 5.90 升到 6.43 cm，平面速度从 0.0481 升到 0.0535 m/s，轮心从 4.12 升到 4.82 cm，TCP 从 1.83 升到 2.62 cm。新版等待阶段共 2,874 个样本，轮心与 TCP RMSE 分别为 15.15 和 4.50 cm。把等待样本并入总体会放大位置误差，也会降低总体速度和 yaw rate RMSE。 [分阶段与同帧对照](../results/m1_interaction_adaptive_tracking/comparison.json)

### 抓取与夹爪

最终策略在 20 场都到达 grasp_end，平均等待 2.855 秒。4 球场景 seed 91403 在 9.00 秒进入等待，9.10 秒达到有效接触并恢复，13 个步长观测到双指接触。双指接触期间球心最低约 20.8 mm，球体随后回到地面。最终权重在所有评估场景的最大首球抬升约 1.0 mm，远小于触发真实抓取所需的 35 mm。等待阶段平均参考单指开度为 27.50 mm、residual −14.86 mm、目标 12.64 mm、实际 12.54 mm。曲线显示明确定时闭爪和较强负向 residual，接触后的抬升依旧缺失。 [抓取与时钟曲线](../results/m1_interaction_adaptive_tracking/grasp_interaction.png) · [物理接触数据](../results/m1_interaction_adaptive_tracking/grasp_diagnostics.json)

补测了第 412 块（约 18 分钟）。它按归档 checkpoint 的前 10 个训练块真实抓取数最高选出，当时记录 223 次训练抓取。用同样的 20 场开启辅助，从出生状态得到 17 场双指触球、15 场时钟恢复，最终仍为 0 场真实抓取、0 场辅助介入和 0 场投放。第 483 块的接触稳定性低于这个补测点。训练中的抓取和投放来自含 RSI、AR(1)、在线训练参考及触发后辅助的条件，独立评估体现的是出生起点下的确定性闭环表现。 [中间 checkpoint 逐场](../results/m1_interaction_adaptive_tracking/evaluation_intermediate.json)

### 转向抬腿

三个原固定窗口各覆盖 90 个共同帧。yaw rate RMSE 从 0.473 降至 0.321 rad/s，yaw RMSE 从 0.192 降至 0.085 rad。轮心 RMSE 从 3.78 增至 3.92 cm，实际离地高度 RMSE 约 2.13 cm，参考峰值约 5.47 cm，实际最大峰值从 1.97 cm 变为 1.50 cm。逐帧接触一致率从 58.70% 升至 61.57%。实际接触切换仍多于参考，105 次增至 140 次，参考为 38 次，其中 ±5 帧内匹配从 18 次增至 29 次。转向的朝向和角速度跟踪更好，交替抬腿的幅度仍不足。 [四轮离地高度](../results/m1_interaction_adaptive_tracking/wheel_clearance_turns.png) · [逐窗口数据](../results/m1_interaction_adaptive_tracking/turning_metrics.json)

本实验同时应用四项算法改动并追加 60 分钟训练。上述结果反映联合效果，单项贡献需要各自的对照训练。

## 复现

在仓库根目录执行。重新跑实验时请将 run 指向一个新的输出目录。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2

root=logs/m1_multiball
old="$root/teacher_aligned_wheelpos_ar1_60min/teacher.pt"
run="$root/teacher_aligned_interaction_residual_60min"
new="$run/teacher.pt"

taskset -c 0-19 python -u -m supermimic.sugarv2.dynamic_train train \
  --resume "$old" --learning-config configs/m1_supermimic_interaction_aligned.yaml \
  --allow-interaction-migration --device cuda:0 --envs 2048 --steps 24 --minutes 60 \
  --checkpoint-every 10 --output "$run" --bank-capacity 500 --attempt-timeout 120 \
  --cpu-ids 0 2 4 6 8 10 12 13 14 15 16 17 --online-workers 1 --worker-cpus 19 \
  --online-attempts 0 --online-seed 410510 --seed 42 --torch-threads 1 \
  --config experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml
```

主配对评估使用同样的四个独立库、从 frame 0 开始且开启持球辅助，提供至多 14,000 个物理控制步。省略两份权重的 --assist-hold 即可复现无辅助对照。统计截止于实际物理终止。重算的平面速度和 yaw rate 采用同一算法，同时存档历史 3D 世界线速度 RMS。等待样本和常规跟踪样本分开统计，配对比较在每个场景相同的球序和参考帧取首个常规样本。

```bash
eval_dir=$(mktemp -d "$root/interaction_pair.XXXXXXXX")
banks=(--bank "$root/eval_1" --bank "$root/eval_2" --bank "$root/eval_3" --bank "$root/eval_4")
for phase in before after; do
  checkpoint="$old"
  if [[ "$phase" == after ]]; then checkpoint="$new"; fi
  taskset -c 18 python -m supermimic.sugarv2.dynamic_train evaluate \
    --checkpoint "$checkpoint" "${banks[@]}" --assist-hold --steps 14000 \
    --trajectory "$eval_dir/$phase.npz" --output "$eval_dir/$phase.json"
done
MPLBACKEND=Agg python scripts/compare_m1_dynamic_interaction.py \
  --before "$eval_dir/before.npz" --after "$eval_dir/after.npz" \
  --before-evaluation "$eval_dir/before.json" --after-evaluation "$eval_dir/after.json" --output-dir "$eval_dir"
MPLBACKEND=Agg python scripts/compare_m1_dynamic_wheels.py \
  --before "$eval_dir/before.npz" --after "$eval_dir/after.npz" \
  --turns results/m1_wheel_tracking_ar1/turns.json --output-dir "$eval_dir"
```

### 回放

```bash
./scripts/play_m1_dynamic_teacher.sh 1 "$new" --assist-hold
./scripts/play_m1_dynamic_teacher.sh 2 "$new" --assist-hold
./scripts/play_m1_dynamic_teacher.sh 3 "$new" --assist-hold
./scripts/play_m1_dynamic_teacher.sh 4 "$new" --assist-hold --reference e7eaee7d9066-6e7213b7f572-4-000000000001650b
```

同样的命令将 "$new" 换成 "$old" 可查看上一轮权重。报告引用的固定转向参考与上一轮保持一致。 [转向起始帧](../results/m1_wheel_tracking_ar1/turns.json)

## 版本与归档

- 正式训练代码提交为 a02264e。起始报告提交为 e514560c3829e9851b3740b63d12e558da446c5d。
- 配置、输入语义、奖励与时间推进分别在 configs/m1_supermimic_interaction_aligned.yaml、dynamic_control.py、dynamic_reference.py、dynamic_learning.py 中。训练、迁移和物理诊断在 dynamic_train.py、dynamic_actions.py、dynamic_unilab.py、dynamic_policy_trace.py 中。
- 归档包含小型统计 JSON 和两张曲线图。模型、全部训练日志、逐帧 NPZ 和运动库保存在本机 logs/m1_multiball/。
