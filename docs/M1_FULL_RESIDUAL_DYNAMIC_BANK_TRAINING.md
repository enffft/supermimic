# CoMotive M1 全身 Residual Teacher 训练

## 动作与参考时钟

Actor 和 Encoder 沿用 164D 条件输入、64D 参考潜变量和 23D 输出。腿和臂的参考关节角各加 ±0.35 rad Residual，轮子从参考角速度加 ±3.0 rad/s Residual，单指夹爪开度加 ±15 mm Residual。真实采样的 AR(1) 噪声在 tanh 前施加。动作饱和后转为归一化执行命令，由物理控制、Replay、World Model、动作历史和辅助释放共享。旧动作的归一化格式和出生中心沿用，腿和臂的尺度在此次从零训练前一次性扩至可表达原 MuJoCo 安全限位的范围，轮速上限仍为 ±9 rad/s。500 条已审核参考的观测归一化定义来自第 575 块元数据。旧权重保留原有动作映射，第 483 块独立回放与历史物理状态、参考帧、夹爪指令和轮地接触逐位相同。 [配置](../configs/m1_supermimic_full_residual.yaml) · [执行动作](../src/supermimic/sugarv2/dynamic_reference.py)

已真实抬升抓取后继续执行抬升和转向。到达生成器的 loaded ALIGN 结束帧时，若实际机身到篮筐中心的水平角误差超过 20°，冻结该帧，轮速和速度命令归零，未来参考限制在冻结帧。Actor 仍可执行全身 Residual，满足容差即恢复，持续超差 250 控制步则终止。旧参考从任务标签的 TRANSPORT 边界反推，520 条训练和独立参考的 1,255 个目标球均能在该边界满足容差，参考最大误差 2.70°。真实和想象共用时钟。抓取等待、投放和失稳条件沿用。上一轮奖励和 2880 的价值上界保持一致，等待惩罚只按 grasp_end 计时。 [预检](../results/m1_full_residual_dynamic_bank/preflight.json)

## 动态 Motion Bank

训练从已审核的 500 条参考开始，容量为 1,000。采样维持原球数分布。在线任务按各球数的容量缺口优先生成，共享几何、参考质量、动作包络和事件校验。容量满且没有安全槽位时暂停派发，槽位释放后继续。单次任务成功、RSI 和部分投放均不构成掌握证据。候选要求最近五次出生起点回合至少四次全任务成功且无失稳，之后做三次真实无辅助确定性复测。复测在低频同步点运行。

每类保留约 10% 的已掌握参考用于复习。被选中退出的参考停止参与新环境采样，等待真实环境和 Replay 中最后一个引用自然消失。在下一学习块开始前压缩 CPU 和 GPU 的连续帧存储，并一起更新环境和 Replay 的剩余整数索引。已退参考的源文件保留供历史 checkpoint 回放。Checkpoint 存储活动路径与句柄、按永久 ID 统计的掌握记录、退出状态及在线 seed。恢复重新构建物理状态和 Replay，同步保留未退出的参考和训练进度。 [库管理](../src/supermimic/sugarv2/dynamic_curriculum.py)

## 启动前实测

20 场固定出生状态以零 Residual 和真实 PD / 轮速控制执行。按任务时钟的评测中失稳 0/20、抓取 0/20，20 场均在 grasp_end 超时。动作裁剪率为 0。机身 XY、高度、四轮轮心和 TCP 位置 RMSE 分别为 0.680 m、0.031 m、0.037 m 和 1.085 m，实际轮胎净空峰值 6.45 mm。附加诊断强制按参考帧完整执行 100,905 个物理步，20 场均未跌倒，TCP RMSE 为 4.06 m。行进中的速度与参考差距仍大。离地轮速方向核对以正负 3 rad/s 驱动四个轮轴，八个方向均正确，速度最大误差 0.00163 rad/s。 [零 Residual 逐场](../results/m1_full_residual_dynamic_bank/zero_residual_evaluation.json) · [完整 PD 轨迹统计](../results/m1_full_residual_dynamic_bank/reference_pd_uninterrupted.json) · [轮速实测](../results/m1_full_residual_dynamic_bank/signed_wheel_actuators.json)

| 烟雾测试 | WM / Actor / Critic 更新 | 在线入库 | 回收 |
| --- | ---: | ---: | ---: |
| 32 环境 CPU，库从 8 增至 12 | 580 / 290 / 580 | 4 | 0 |
| 32 环境 CPU，9 条容量 | 146 / 73 / 146 | 2 | 1 |
| 2,048 环境 CUDA，501 条容量 | 190 / 19 / 380 | 2 | 1 |

回收路径使用烟雾测试专用掌握标记驱动，正式训练由真实数据和物理复测触发。通过 39 项回归测试，覆盖实际动作梯度、夹爪与轮速方向、转向门槛、等待超时、CPU/CUDA 库一致性和多次回收。CPU 动态库另做真实续训测试，验证活动列表、累计步数、回收状态及在线 seed。CUDA 烟雾测试峰值保留显存 4,262 MiB，实测吞吐约 1,143 步/秒。烟雾测试为观察 Actor 更新将预热设为 0。 [烟雾数据](../results/m1_full_residual_dynamic_bank/preflight.json)

清理前后文件系统可用空间分别为 124,612,915,200 和 125,043,855,360 字节。清理内容为 17 个旧预检权重文件和 29 个临时 Play 轨迹，移除文件占用 430,940,160 字节，约 411 MiB。核对保留第 382、483、513、575 块、500 条源参考、四个独立评测库及引用的场景和出生参考。 [清理清单](../results/m1_full_residual_dynamic_bank/disk_cleanup.json)

## 正式训练与回放

第 575 块只提供参考清单、场景和动作元数据。Actor、Encoder、World Model、Critic 及优化器从零初始化，Actor 最后一层初始化为零，完整执行 64 个学习周期的 World Model 预热。保持 2,048 环境、50 Hz、24 步采集、FP32、既有 RSI 与在真实抬升后才能触发的持球辅助。按每 10 块保存权重，并保存最接近 30、60、120、180、240 分钟的权重。在线 seed 从 410524 起步，已核对历史生成和独立预检的 seed 日志。 [训练配置](../configs/m1_supermimic_full_residual.yaml) · [seed 核对](../results/m1_full_residual_dynamic_bank/preflight.json)

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
py="$HOME/miniconda3/envs/go2_unilab/bin/python"
root=logs/m1_multiball
source="$root/teacher_aligned_stability_slip_wait_60min/teacher.pt"
run="$root/teacher_full_residual_dynamic_bank_240min"

taskset -c 0-19 "$py" -u -m supermimic.sugarv2.dynamic_train train \
  --bank-from-checkpoint "$source" --learning-config configs/m1_supermimic_full_residual.yaml \
  --device cuda:0 --envs 2048 --steps 24 --minutes 240 --checkpoint-every 10 \
  --output "$run" --bank-capacity 1000 --attempt-timeout 120 \
  --cpu-ids 0 2 4 6 8 10 12 13 14 15 16 17 --online-workers 1 --worker-cpus 19 \
  --online-attempts 0 --online-seed 410524 --seed 42 --torch-threads 1 --assist-hold \
  --config experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml

for balls in 1 2 3 4; do
  ./scripts/play_m1_dynamic_teacher.sh "$balls" "$run/teacher.pt"
done
./scripts/play_m1_dynamic_teacher.sh 4 "$run/teacher.pt" --assist-hold
```

复现零 Residual 基线时，使用同一 `source` 和四个固定评测库。

```bash
eval_out=$(mktemp -d "$root/eval_full_residual.XXXXXXXX")
banks=(--bank "$root/eval_1" --bank "$root/eval_2" --bank "$root/eval_3" --bank "$root/eval_4")
"$py" -m supermimic.sugarv2.dynamic_train evaluate --checkpoint "$source" "${banks[@]}" \
  --zero-residual --learning-config configs/m1_supermimic_full_residual.yaml \
  --steps 14000 --output "$eval_out/zero.json" --trajectory "$eval_out/zero.npz"
```

## 四小时训练结果

正式训练在 14,401.18 秒到达墙钟预算，第 357 块保存最终权重，共 17,547,264 个物理控制步。World Model 更新 17,130 次，Actor 更新 1,649 次，Critic 更新 32,980 次。吞吐为 1,218.46 步/秒，实际 WM Replay Ratio 为 15.994×。CUDA 峰值保留显存为 5,042 MiB。采集日志未出现非有限 loss 或梯度值。训练代码版本为 `5b7a5e5`。 [训练统计和权重哈希](../results/m1_full_residual_dynamic_bank/training.json)

27,294 个已结束的训练回合中失稳 32 次（0.12%），真实抬升和投放均为 0。共记录 21 次抓取等待中达到稳定接触，最后一次在第 22 块，均未触发真实抬升。第 24 块起没有新的双指触球回合。线上 615 次生成尝试中，500 条通过审核并入库，最终在第 341 块达到 1,000 条容量，四类各 250 条。已掌握和回收均为 0，满库后暂停生成符合运行条件。最终 CPU、GPU 各分配 1.64 GB 参考帧存储，引用的参考文件合计约 7.57 GB。 [训练统计](../results/m1_full_residual_dynamic_bank/training.json)

## 固定 20 场配对评测

从出生状态确定性评测，关闭 RSI 和探索，每个球数 5 场，每场上限 14,000 个物理控制步。历史权重按各自保存的动作及时钟定义运行。下表为无辅助结果，误差按各策略实际使用的参考帧计算。历史权重的跟踪误差包含各自不同长度的等待。 [配对与分阶段统计](../results/m1_full_residual_dynamic_bank/evaluation_comparison.json)

| 权重 | 物理步数 | Base XY RMSE | Yaw RMSE | 四轮轮心 RMSE | TCP RMSE | 首球最近距离中位数 | 任意触球 / 双指 / 真实抬升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 483 | 23,740,416 | 8.00 cm | 0.072 rad | 8.44 cm | 3.16 cm | 1.77 cm | 20 / 11 / 0 |
| 历史 513 | 25,214,976 | 7.72 cm | 0.085 rad | 9.60 cm | 5.94 cm | 1.58 cm | 20 / 13 / 6 |
| 历史 575 | 28,262,400 | 5.44 cm | 0.052 rad | 11.23 cm | 6.36 cm | 3.16 cm | 13 / 2 / 0 |
| 零 Residual | 0 | 67.97 cm | 0.762 rad | 3.67 cm | 108.46 cm | 143.25 cm | 0 / 0 / 0 |
| 新 30 分钟 | 2,457,600 | 69.33 cm | 0.705 rad | 6.27 cm | 106.90 cm | 137.18 cm | 2 / 0 / 0 |
| 新 60 分钟 | 4,620,288 | 61.85 cm | 0.648 rad | 5.74 cm | 95.88 cm | 129.73 cm | 0 / 0 / 0 |
| 新 120 分钟 | 8,798,208 | 94.11 cm | 0.699 rad | 3.66 cm | 126.57 cm | 140.91 cm | 0 / 0 / 0 |
| 新 180 分钟 | 13,123,584 | 69.72 cm | 0.748 rad | 4.64 cm | 114.14 cm | 142.44 cm | 0 / 0 / 0 |
| **新 240 分钟** | **17,547,264** | **59.66 cm** | **0.650 rad** | **3.90 cm** | **97.80 cm** | **106.59 cm** | **0 / 0 / 0** |

五份新权重在固定集开关辅助均为 0/20 抬升、0/20 持球达两秒、0/20 到达篮口、0/20 投放、0/20 完整收集和 0/20 失稳。最终策略两组的状态、参考帧、触球和终止逐帧一致，均在 grasp_end 等待 5 秒后超时。历史 513 开启辅助时仍有 6/20 真实抬升和 6/20 持球达两秒，投放 0/20。 [最终无辅助](../results/m1_full_residual_dynamic_bank/evaluation_final_fixed.json) · [最终有辅助](../results/m1_full_residual_dynamic_bank/evaluation_final_assisted.json)

## 新随机 40 场

每类球数各生成 10 个通过相同运动审核的场景。相对于训练库和固定评测库，40 个场景的 seed 和场景指纹均独立。最终策略开关辅助的轨迹逐帧一致，各有 2/40 场单指触球且无双指触球。两场触球都发生在单球场景。四个球数类别均为 0/10 完整收集，合计 0/40。失稳 0/40，40/40 在 grasp_end 等待超时。按球统计，0/40 已尝试首球实现真实抬升，0/40 持球达两秒，0/40 到篮口，0/40 实际投放，任务要求收集的 100 颗球中最终留篮 0/100。 [随机场景清单](../results/m1_full_residual_dynamic_bank/random_holdout_manifest.json) · [无辅助逐场](../results/m1_full_residual_dynamic_bank/evaluation_random_fixed.json) · [有辅助逐场](../results/m1_full_residual_dynamic_bank/evaluation_random_assisted.json)

## 运动与抓取时钟

最终权重改善了零 Residual 的部分移动跟踪。三个配对转向窗口的实际最大抬轮从 1.54 mm 增至 33.82 mm，参考峰值为 54.69 mm。抬轮集中在前右轮和左后轮，另两轮的实际摆动幅度仍然很小。三段的 yaw 误差均下降。固定场景全程四轮同时接地比例从 98.1% 降至 93.2%，接地轮轴侧滑 RMS 从 0.0137 增至 0.0234 m/s。闭爪窗口四轮同时接地均为 100%，最终机身均高 32.35 cm，参考为 27.50 cm，较参考高 4.85 cm。 [转向离地高度](../results/m1_full_residual_dynamic_bank/wheel_clearance_turns.png) · [配对转向指标](../results/m1_full_residual_dynamic_bank/turning_metrics.json) · [抓取姿态](../results/m1_full_residual_dynamic_bank/grasp_posture.json)

最终策略进入等待时的 TCP 到球心距离中位数为 1.084 m。整个等待窗口的机身系 TCP 跟踪 RMSE 为 22.26 cm，零 Residual 为 4.21 cm。同时，夹爪 Residual 的中位数接近 +15.0 mm 的上限，实际单指开度中位数为 44.45 mm，同阶段参考开度为 27.50 mm。结果显示接近目标、机身系末端跟踪和夹爪闭合均有偏差。由于训练及独立评测都未发生真实抬升，篮筐朝向门槛未获实测，无法据此评价运输和释放阶段。 [时钟和触球曲线](../results/m1_full_residual_dynamic_bank/grasp_clock.png) · [汇总指标](../results/m1_full_residual_dynamic_bank/evaluation_comparison.json)

四小时方案改善了零 Residual 的部分转向与底盘指标，历史第 513 块仍是固定集里唯一录得真实抬升的权重。动作方式、数据与时钟同时改变，且历史权重有不同训练预算，配对结果衡量各策略的实际表现。

## 正式评测与回放复现

`teacher.pt` 与 `teacher_240min.pt` 的哈希一致。测试同时记录 `teacher_030min.pt`、`teacher_060min.pt`、`teacher_120min.pt`、`teacher_180min.pt`。回放验证修复了单场 NPZ 导出对一维物理时间轴的索引，最终及历史权重均通过真实无界面回放。 [权重哈希](../results/m1_full_residual_dynamic_bank/training.json) · [评测绘图脚本](../scripts/compare_m1_full_residual.py)

```bash
./scripts/play_m1_dynamic_teacher.sh 4 "$run/teacher.pt" \
  --reference e7eaee7d9066-6e7213b7f572-4-000000000001650a --assist-hold

eval_out=$(mktemp -d "$run/eval_repeat.XXXXXXXX")
banks=(--bank "$root/eval_1" --bank "$root/eval_2" --bank "$root/eval_3" --bank "$root/eval_4")
for variant in fixed assisted; do
  options=()
  if [[ "$variant" == assisted ]]; then options=(--assist-hold); fi
  "$py" -m supermimic.sugarv2.dynamic_train evaluate --checkpoint "$run/teacher.pt" \
    "${banks[@]}" "${options[@]}" --steps 14000 \
    --trajectory "$eval_out/final_$variant.npz" --output "$eval_out/final_$variant.json"
done
```

将 `teacher.pt` 替换为对应的时点文件即可复跑中间权重。用 `python -m tools.ball_collection.dynamic_bank` 复建随机库时，读取清单中的生成配置与起始 seed，每个球数运行 `--ball-count N --workers 2 --attempts 60 --count 10 --attempt-timeout 120`，然后用四个新库替换上述 `banks`。完整权重、轨迹和生成数据保留在本地。 [重建种子与场景指纹](../results/m1_full_residual_dynamic_bank/random_holdout_manifest.json)
