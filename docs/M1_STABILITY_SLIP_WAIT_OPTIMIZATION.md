# CoMotive M1 底盘稳定性、轮轴滑移与抓取等待

## 本轮训练目标

从第 483 块、第 2,318 个学习周期、累计 23,740,416 个控制步的 checkpoint 续训。此前独立评估在闭爪时的四轮接地率为 36.1%，闭爪后一秒轮心位置 RMSE 为 15.21 cm，19/20 场在 grasp_end 超时。训练保留 500 条参考、原动作语义、AR(1) 和既有交互奖励。 [起点报告](M1_INTERACTION_ADAPTIVE_TRACKING.md) · [抓取姿态审计](M1_GRASP_POSTURE_AUDIT.md)

## 奖励和时钟

旧 XYZ 和四元数联合项换成四个独立跟踪项。平面位置的权重与尺度为 1.0、0.24 m，机身高度为 1.0、0.05 m，机身倾斜为 1.0、0.15，yaw 为 0.6、0.20 rad。各项按相应平方误差除以尺度平方指数衰减。倾斜误差取实际和参考在各自完整机身系中投影的单位重力方向之差，yaw 差规约至 ±π。四项都以当前参考帧为目标，包括抓取时正常的前倾和下蹲。正奖励理论上界为 28.8，gamma=0.99 时价值上界为 2880。 [奖励](../src/supermimic/sugarv2/dynamic_reference.py) · [上界](../src/supermimic/sugarv2/dynamic_learning.py)

轮心速度通过解析 FK 和解析时间导数计算。用轮轴 $a$ 的水平单位投影 $n$ 度量侧滑。轮心到轮地支撑点的水平分量与 $n$ 平行，因此它与任意角速度的叉积在 $n$ 上投影为零。支撑点垂直分量 $r_z$ 对侧滑的贡献为 $r_z(\omega_y n_x-\omega_x n_y)$，其中角速度包括根转动和 ABAD。HIP、KNEE 与轮自身自转贡献沿 $a$，其对侧滑的投影同样为零。圆柱半径、半宽、带符号轴向偏置从实际 MJCF 一次加载。接近水平时使用与生成器相同的 0.0035 轴向插值选取支撑点，离地净空按圆柱最低点计算。 [FK、几何与侧滑](../src/supermimic/sugarv2/dynamic_wheels.py) · [生成器](../tools/ball_collection/contact_planner.py)

$$
c_i=\operatorname{sigmoid}\!\left(\frac{0.003-h_i}{0.003}\right),\qquad
r_{\mathrm{slip}}=-\frac{0.5}{4}\sum_i \operatorname{stopgrad}(c_i)
            \left(\frac{v_{\mathrm{lat},i}}{0.15}\right)^2.
$$

真实采样和 imagination 共用上述接触点模型与软接地权重。实测轮地接触由 MuJoCo 传感器提供，仅用于校验和统计。训练日志分开记录全部轮帧、真实接地、转向接地和闭爪接地的滑移。诊断滑移是以物理步后关节状态算出的轮胎支撑点速度，法向接触标签由物理传感器给出。 [评估轨迹](../src/supermimic/sugarv2/dynamic_policy_trace.py)

grasp_end 等待阈值从 150 增至 250 步。共享奖励用本步结算后的 grasp_end WAIT 计数计算 $-0.5\cdot N_{\rm wait}\cdot0.02$，从等待的第一个物理步开始，最后一个超时步为 −2.5。首次到达边界计数为零，满足接触条件恢复时钟的步计数清零。safe_lift 和投放继续沿用既有超时。Actor 和 Critic 可从冻结参考、状态与 HOLD 资格读取相关上下文，输入中没有累计等待时长，等待计数本身不参与梯度。学习通过接触相关收益、预测动力学和价值目标间接利用这一代价。 [任务和训练入口](../src/supermimic/sugarv2/dynamic_train.py)

## 训练前验证

MuJoCo 实际 XML 的前后轮碰撞体半径为 0.0975 m、半宽 0.0235 m、轴向偏置 ±0.007 m。在静止、滚动、横拖、原地转向、倾斜、单腿摆动、抓取下蹲和非零轮速构型中，用同一世界支撑点的 MuJoCo 解析 Jacobian 对比可微速度，最大差约 $3.4\times10^{-9}$ m/s。与生成器速度函数的最大差同量级。与 MuJoCo 圆柱最低点净空的最大差约 $9.8\times10^{-9}$ m。另核对独立库 348,656 个导出的接地轮帧，和生成器保存的 lateral_slip_residual 相差约 $7.7\times10^{-6}$ m/s RMS。CPU/CUDA 一致性、软门控梯度隔离、通过 WM 向 Actor 的侧滑梯度和 250 步等待边界均通过测试。 [预检数据](../results/m1_stability_slip_wait/preflight.json) · [回归测试](../tests/test_m1_supermimic_alignment.py)

第 483 块独立基线的软门控在真实接地轮帧均值为 0.792，无接触轮帧为 0.320。取 0.5 作二值诊断，和实际接触一致率为 97.1%。三固定转向窗口的接地侧滑 RMS 为 0.0911 m/s，直行参考支撑段为 0.0114 m/s，全程为 0.0483 m/s。该基线在任何新训练开始前测量。 [基线滑移与软门控](../results/m1_stability_slip_wait/clock_ab.json)

### 第 483 块时钟对照

同一旧权重、同一出生状态、同一速度和夹爪映射。两组使用同一批 20 个场景，关闭探索、RSI 和持球辅助。B 组仅关闭 grasp_end 冻结，保留原有真实抓取门槛和后续任务逻辑。到达 grasp_end 为止的物理轨迹逐位相同。

| 指标 | A 启用原 3 秒冻结 | B 关闭冻结 |
| --- | ---: | ---: |
| 闭爪阶段四轮同时接地 | 36.1% | 36.1% |
| 闭爪阶段机身高 / 横滚 RMS | 37.28 cm / 5.56° | 37.28 cm / 5.56° |
| 闭爪后 1 秒四轮同时接地 | 96.7% | 97.5% |
| 闭爪后 1 秒机身高度 | 37.40 cm | 36.92 cm |
| 闭爪后 1 秒横滚 RMS | 6.94° | 6.59° |
| 闭爪后 1 秒轮心 RMSE | 15.21 cm | 14.25 cm |
| 闭爪后 1 秒接地侧滑 RMS | 0.0374 m/s | 0.0319 m/s |
| 双指触球 / 真抓 / 投放 | 11 / 0 / 0 | 11 / 0 / 0 |

关闭冻结对后续一秒的支撑有小幅影响，闭爪时的异常姿态在冻结前已经存在。该对照仅改变部署时的执行时钟，训练行为与收敛的因果贡献需要另做训练对照。 [配对逐项统计](../results/m1_stability_slip_wait/clock_ab.json)

### 迁移和预检运行

使用 --allow-stability-migration 从 interaction v3 权重升级。零更新迁移逐位校验了 Actor（含夹爪行）、Encoder、WM、Critic 和三套优化器，以及 Replay credit、预热完成标志和累计计数。动作、物理场景及 500 条参考路径与顺序一致。默认回放第 483 块重现原评估的逐帧物理状态、参考时钟和接触。32 环境 CPU 及 2,048 环境有界 CUDA smoke 覆盖了完整更新。两者数据保存在独立目录，正式运行从第 483 块原 checkpoint 恢复。 [预检记录](../results/m1_stability_slip_wait/preflight.json)

## 60 分钟续训结果

训练于 3,604.44 秒达到墙钟预算，新增 92 块、4,521,984 个真实控制步和 438 个学习周期。最终权重为第 575 块，累计 28,262,400 步和 2,756 个学习周期。第 483、513、575 块的 500 条参考路径、顺序和动作定义一致。训练保持 2,048 环境、AR(1)、RSI 和 `assist_hold=True`。代码版本为 `f62248d`，通过 35 项回归测试及独立 CPU/CUDA smoke。 [训练统计](../results/m1_stability_slip_wait/training.json) · [预检](../results/m1_stability_slip_wait/preflight.json)

训练中记录 430 次真实抬升，每次均在达到真实抓取门槛后触发持球辅助。共记录 234 次辅助持球掉球、1 次投放和 1 次完整任务成功。6,820 次进入等待，480 次恢复、5,638 次超时，已结束的等待平均 4.614 秒、中位 5 秒。训练失稳为 51/5,974 回合（0.85%），上一轮为 0/7,895。监控的近期窗口在第 550–552 块达到 36 次失稳，日志只保留各块聚合值，无法确定这些失稳发生在等待的哪个阶段。三组独立评测均无失稳。 [训练统计](../results/m1_stability_slip_wait/training.json)

端到端吞吐从 1,377.65 降至 1,254.56 步/秒（−8.9%）。每次 Actor 更新从 3.91 增至 4.53 秒（+15.9%），WM 更新从 0.299 增至 0.318 秒（+6.1%）。Actor 计时涵盖完整 imagination 与 BPTT，未单独测滑移 FK 的耗时。实际 WM Replay Ratio 为 15.977×，有效为 15.873×，CUDA 训练进程峰值保留显存为 3,214 MiB。92 块的 loss 和梯度统计均有限，Actor 梯度峰值约 28,345。Critic loss 首末块为 267.1→1,470.9，均值价值预测为 499.9→535.3。 [训练统计](../results/m1_stability_slip_wait/training.json)

## 20 场固定场景配对评测

三组使用相同的四个独立库，各球数 5 场，从参考第 0 帧的完整出生状态开始。采用确定性策略，关闭探索、RSI 和持球辅助。每场预算 14,000 物理步，实际回合长在 456–823 步内，按任务终止。跟踪误差对当前参考帧计算，结果 JSON 同时给出正常跟踪与等待阶段指标。中间点在查看其独立结果前选定。第 513 块截至保存时的 10 块录得各归档窗口最多的 77 次时钟恢复后真实抬升，机身高度和横滚跟踪 RMSE 均值为 6.71 cm 和 0.0685 rad。 [选择数据](../results/m1_stability_slip_wait/training.json) · [最终对比](../results/m1_stability_slip_wait/comparison.json) · [中间点对比](../results/m1_stability_slip_wait/comparison_intermediate.json)

| 指标 | 483 基线 | 513 中间 | 575 最终 |
| --- | ---: | ---: | ---: |
| Base XY RMSE | 8.00 cm | 7.72 cm | **5.44 cm** |
| Base yaw RMSE | 0.0725 rad | 0.0845 rad | **0.0522 rad** |
| 平面速度 RMSE | 0.0514 m/s | 0.0602 m/s | **0.0480 m/s** |
| Yaw rate RMSE | 0.1807 rad/s | 0.1877 rad/s | **0.1095 rad/s** |
| 四轮轮心 RMSE | 8.44 cm | 9.60 cm | 11.23 cm |
| TCP RMSE | 3.16 cm | 5.94 cm | 6.36 cm |
| 最近球心距离中位数 | 17.66 mm | 15.83 mm | 31.63 mm |
| 双指触球场景 | 11/20 | 13/20 | 2/20 |
| 时钟恢复，3 秒内 / 5 秒内 | 1 / 1 | 6 / 6 | 0 / 0 |
| 等待超时场景 | 19/20 | 14/20 | 20/20 |
| 已结束等待的平均时长 | 2.855 s | 3.586 s | 5.000 s |
| 成功恢复的平均等待 | 0.100 s | 0.287 s | 无恢复 |
| 真实抬升抓取 | 0/20 | **6/20** | 0/20 |
| 投放 / 失稳 | 0 / 0 | 0 / 0 | 0 / 0 |

第 513 块的 6 场均在 0.18–0.32 秒内达到时钟恢复条件，随后达到真实抬升门槛，又全部以掉球终止，均未保持两秒。第 575 块双指触球减少，20 场全部达到 5 秒超时。这组评测没有出现 3 秒以后的成功恢复。 [最终逐场](../results/m1_stability_slip_wait/evaluation_after.json) · [中间点逐场](../results/m1_stability_slip_wait/evaluation_intermediate.json) · [最终抓取曲线](../results/m1_stability_slip_wait/grasp_interaction.png) · [中间点抓取曲线](../results/m1_stability_slip_wait/grasp_interaction_intermediate.png)

### 开启持球辅助的配对评测

按同一固定 20 场重复评测三份权重，显式传入 `--assist-hold`。辅助在实际球体满足真实抬升抓取门槛后介入。从出生到首个真实抓取或回合终止，各权重的开关辅助两组状态和参考帧逐位相同。 [辅助逐场数据](../results/m1_stability_slip_wait/evaluation_assisted.json)

| 指标 | 483 基线 | 513 中间 | 575 最终 |
| --- | ---: | ---: | ---: |
| 真实抬升抓取 | 0/20 | 6/20 | 0/20 |
| 持球辅助介入 | 0/20 | 6/20 | 0/20 |
| 持球达到 2 秒 | 0/20 | 6/20 | 0/20 |
| 辅助掉球 | 0/20 | 6/20 | 0/20 |
| 投放成功 / 失稳 | 0 / 0 | 0 / 0 | 0 / 0 |

第 513 块六场的辅助实际持续 12.72–24.32 秒。随后六场均在夹爪达到打开条件时未满足篮口上方释放条件，按辅助掉球终止。第 575 块 20 场全在真实抓取前超时，因此辅助没有介入。 [逐场辅助步数与终止原因](../results/m1_stability_slip_wait/evaluation_assisted.json) · [辅助释放判断](../src/supermimic/sugarv2/dynamic_reference.py)

### 抓取底盘姿态

| 相对闭爪事件的指标 | 483 基线 | 513 中间 | 575 最终 |
| --- | ---: | ---: | ---: |
| 闭爪四轮同时接地 | 36.1% | 42.4% | **76.1%** |
| 闭爪两轮及以下接地 | 11.8% | 12.9% | **1.8%** |
| 闭爪高度均值，参考 27.50 cm | 37.28 cm | 36.24 cm | 37.66 cm |
| 闭爪高度 RMSE | 9.85 cm | 8.77 cm | 10.19 cm |
| 闭爪横滚 RMS，参考 0° | 5.56° | 1.73° | 8.57° |
| 闭爪俯仰 RMS，参考 10.89° | 12.55° | 13.95° | 10.18° |
| 闭爪俯仰跟踪 RMSE | 2.27° | 3.58° | 1.13° |
| 闭爪后 1 秒四轮同时接地 | 96.7% | 91.8% | 95.1% |
| 闭爪后 1 秒高度均值 | 37.39 cm | 36.01 cm | 41.11 cm |
| 闭爪后 1 秒横滚 RMS | 6.94° | 4.56° | 4.20° |
| 闭爪后 1 秒俯仰 RMS / 跟踪 RMSE | 8.98° / 2.03° | 8.28° / 3.44° | 7.18° / 3.84° |
| 闭爪后 1 秒轮心 RMSE | 15.21 cm | 16.09 cm | 17.52 cm |
| 闭爪后 1 秒平均水平漂移 | 2.55 cm | 3.71 cm | 4.12 cm |

最终策略闭爪时支撑更完整，闭爪后一秒的横滚 RMS 降低，下蹲仍未跟上参考。闭爪时右后轮在机身系的平均前向坐标从 −30.3 cm 移到 −43.4 cm，左后轮约为 −30.4 cm，后腿支撑的前后位置更不对称。右后轮的闭爪接地率从 51.1% 升至 95.3%，此时接地率最低的是左前轮（81.6%）。这些变化与闭爪横滚增大、闭爪后轮心偏差增大同时出现。 [分轮姿态](../results/m1_stability_slip_wait/comparison.json)

### 接地滑移与转向抬轮

| 接地轮轴方向速度 | 483 基线 | 513 中间 | 575 最终 |
| --- | ---: | ---: | ---: |
| 全程接地 RMS | 0.0483 m/s | 0.0444 m/s | 0.0426 m/s |
| 三个固定转向窗口接地 RMS | 0.0911 m/s | 0.1102 m/s | 0.1147 m/s |
| 直行参考段接地 RMS | 0.0114 m/s | 0.0171 m/s | 0.0162 m/s |
| 闭爪后 1 秒接地 RMS | 0.0374 m/s | 0.0331 m/s | 0.0553 m/s |

最终策略全程真实接地轮帧占比从 92.7% 增至 97.2%，固定转向窗口从 87.3% 降至 83.3%。三个窗口中参考最大抬轮约 5.47 cm，实际最大值从 1.50 cm 降至 0.52 cm。实际接触与参考标签的一致率从 61.6% 降至 56.7%。四轮合计接触切换从 140 增至 256 次，参考为 38 次，其中 ±5 帧内配对的切换从 29 增至 30 次。转向 yaw rate RMSE 在三个窗口都下降，接地侧滑增大，抬轮峰值下降。直行段前向速度 RMSE 从 0.0403 降至 0.0377 m/s，该段侧滑小幅上升。全程接地占比未显示普遍抬腿规避的迹象，转向中增加的短暂离地也未产生接近参考的抬轮高度。 [转向窗口逐轮数据](../results/m1_stability_slip_wait/turning_metrics.json) · [离地高度曲线](../results/m1_stability_slip_wait/wheel_clearance_turns.png) · [各阶段接地与滑移](../results/m1_stability_slip_wait/comparison.json)

本轮结果同时包含机身奖励拆分、轮轴滑移惩罚、等待时限与惩罚变更，以及 60 分钟额外训练。配对结果衡量这些变化的联合效果，无法单独归因于任一修改。

## 训练、评测与回放命令

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2

root=logs/m1_multiball
old="$root/teacher_aligned_interaction_residual_60min/teacher.pt"
run="$root/teacher_aligned_stability_slip_wait_60min"
new="$run/teacher.pt"

taskset -c 0-19 python -u -m supermimic.sugarv2.dynamic_train train \
  --resume "$old" --learning-config configs/m1_supermimic_stability_aligned.yaml \
  --allow-stability-migration --device cuda:0 --envs 2048 --steps 24 --minutes 60 \
  --checkpoint-every 10 --output "$run" --bank-capacity 500 --attempt-timeout 120 \
  --cpu-ids 0 2 4 6 8 10 12 13 14 15 16 17 --online-workers 1 --worker-cpus 19 \
  --online-attempts 0 --online-seed 410512 --seed 42 --torch-threads 1 \
  --config experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml

./scripts/play_m1_dynamic_teacher.sh 1 "$new"
./scripts/play_m1_dynamic_teacher.sh 2 "$new"
./scripts/play_m1_dynamic_teacher.sh 3 "$new"
./scripts/play_m1_dynamic_teacher.sh 4 "$new"

# 第 513 块在此 4 球场景完成真实抬升，随后掉球。
./scripts/play_m1_dynamic_teacher.sh 4 "$run/teacher_000513.pt" \
  --reference e7eaee7d9066-6e7213b7f572-4-0000000000016508
./scripts/play_m1_dynamic_teacher.sh 4 "$old" \
  --reference e7eaee7d9066-6e7213b7f572-4-0000000000016508

# 同一 4 球场景开启持球辅助。第 513 块辅助持球 24.32 秒。
./scripts/play_m1_dynamic_teacher.sh 4 "$run/teacher_000513.pt" \
  --reference e7eaee7d9066-6e7213b7f572-4-0000000000016508 --assist-hold
./scripts/play_m1_dynamic_teacher.sh 4 "$new" \
  --reference e7eaee7d9066-6e7213b7f572-4-0000000000016508 --assist-hold

eval_dir=$(mktemp -d "$run/eval_repeat.XXXXXXXX")
banks=(--bank "$root/eval_1" --bank "$root/eval_2" --bank "$root/eval_3" --bank "$root/eval_4")
for entry in "before:$old" "middle:$run/teacher_000513.pt" "after:$new"; do
  label=${entry%%:*}
  weights=${entry#*:}
  python -m supermimic.sugarv2.dynamic_train evaluate \
    --checkpoint "$weights" "${banks[@]}" --steps 14000 \
    --trajectory "$eval_dir/$label.npz" --output "$eval_dir/$label.json"
done
```

复跑辅助评测时，在上述 `evaluate` 命令附加 `--assist-hold`，并为该组创建单独的 `eval_dir`。

最终权重通过现有脚本的 4 球无界面回放测试。固定转向窗口按参考帧 94–183（91201）、86–175（91305）、89–178（91402）对齐。完整参考 ID 与帧范围见窗口定义。 [固定转向窗口](../results/m1_wheel_tracking_ar1/turns.json)

## 归档

仓库归档预检、时钟对照、训练摘要、配对与逐场指标及曲线。完整 checkpoint、日志、评测轨迹和 Motion Bank 保存在本机 `logs/m1_multiball`。 [结果目录](../results/m1_stability_slip_wait/)
