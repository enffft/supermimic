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

本轮交付截至正式训练启动。最终技能验收仍需用固定 20 场及独立新场景实测，按是否启用持球辅助分别报告。
