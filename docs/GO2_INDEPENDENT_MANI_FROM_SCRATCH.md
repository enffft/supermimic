# Go2 独立 Mani Actor 从零训练

本实验检验随机初始化、全层可训练的 Mani Actor 能否使用现有奖励和 RSI 学会自主搭墙。正式实验用 4,096 个环境训练 120 分钟。当前交付包含启动前短测，任务成绩应以正式训练后的闭环评估为准。[前次架构复盘](GO2_MANI_BRACE_APPROACH60_REVIEW.md) · [P0/P1 奖励和构型报告](GO2_BRACE_REWARD_AND_TRANSITION_REVIEW.md)

## 网络与初始化

|组成|实现|
|---|---|
|Actor 输入|210D 五帧本体历史、3D 引导速度命令和 45D Mani 特权信息。沿用原本体历史排列及各分量缩放。命令与几何维持原尺度。|
|Actor|258→2048→1024→512→256→12，隐藏层 SiLU，均值 tanh。共 3,287,832 个可训练参数，含每关节独立 log_std。|
|Critic|沿用原 Mani Critic 的观测组，独立随机初始化的 512→256→128 隐层和单个标量 Value，共 335,361 个可训练参数。|
|关节命令|原 Mani 完整机械关节范围。关节目标为机械中点加逐关节半范围乘动作，保留原限位、PD 和力矩限制。|
|初始目标|输出层权重均匀采样自 ±0.001，bias 是默认姿态对应归一化动作的 atanh。在全规模短测的初始状态上，均值目标最大偏差低于 0.001 rad。|
|探索|每关节归一化 std 初始化为 0.075 rad 除以该关节动作尺度。用 4,096 个采样目标检查，逐关节经验标准差 0.07360–0.07643 rad，采样动作越界率为零。|

从独立入口创建新 Actor、Critic 和 Adam。训练过程没有加载历史模型。历史 SuperMimic Loco 权重文件 SHA256 复核为 `0b3d8e4bb26173d13a6ce0b99d5eecf43005927a8ab2e01947c4d0311009487a`，与恢复报告一致。独立 checkpoint 通过架构字段 `independent_mani_rsi/1` 选择对应的 Actor，原 Dual-Head 与 Mani RSI 的契约继续有效。[实现](../src/supermimic/push_elevator/independent_mani.py)

## 奖励与课程

采用 E 组奖励。距坡脚 d 从 0.50 m 到 0.42 m 时，线速度与偏航跟踪乘数用 smoothstep 从 1 降到 0.25。两只前足分别记录历史最好进步，取均值后乘 10，核宽 0.32 m。密集接近保持较远脚模式，机身接近权重为 60。承载、稳定、碰撞、净空、机械功率、动作变化和滑移沿用原设置。E 组在上轮的高坡碰撞偏高，这次沿用它来做架构实验。

默认 `--mani-course low` 将 GPU 环境均分到 15°、20°、30°、40°，每坡固定练习与可晋级各一半。完整地形和原有按回合晋级规则仍可用。只有普通站立起点满足末段连续稳定 2 秒且无违规的回合才可晋级。 `--mani-course full` 恢复原九坡起始配比。CPU 本地训练后端只使用 15°，独立评估可以指定其他坡度。

使用现有 RSI 库，三类初始采样概率依次为 50% 站立、20% 接触前、30% 已搭墙。4,096 环境首次实际分配为 **2,033 / 796 / 1,267**。保留原辅助快照的物理状态、关节目标与五帧历史。[配置](../configs/push_elevator/ppo_independent_mani.yaml)

## PPO 参数与 KL 控制

|参数|正式实验值|
|---|---:|
|环境数 / rollout|4096 / 32|
|每个 rollout / minibatch 样本|131,072 / 4,096|
|最大 epochs|5|
|初始学习率|1e-4|
|调度 / 上下限|Adaptive / 1e-5 至 3e-4|
|Desired KL|0.01|
|γ / λ|0.99 / 0.95|
|Clip / entropy coefficient|0.20 / 0.01|

每个 minibatch 步进后核对新策略与采样策略的 KL。若超过 0.03 或计算非有限值，恢复整个更新前的模型及 Adam 状态，学习率减半至配置下限。若超过 0.02 且通过硬保护，接受已完成 minibatch，结束本轮余下优化。每轮按已测的最大 minibatch KL 自适应一次学习率。日志分开记录提前结束、回滚、通过的 minibatch 数和每层剪裁前梯度范数峰值。

## 启动前验证

|后端和规模|更新|最高尝试 KL|最高 clip fraction|回滚 / 接触溢出|
|---|---:|---:|---:|---:|
|CPU 32|3|0.01241|2.75%|0 / 0|
|GPU 128|3|0.02611|8.60%|0 / 0|
|GPU 4096|3|0.02746|9.07%|0 / 0|

GPU 4,096 首三轮实际接受 160、7、5 个 minibatch，后两轮触发 KL 提前结束。随后从全规模保存点恢复到 Update 6，三轮各接受 5 个 minibatch，学习率下调至 1.32e-5，回滚和溢出仍为零。短测后半段实际优化预算远低于 5 个完整 epochs，后续需记录此项。CPU 从 Update 3 保存点继续跑到 Update 4，恢复了优化器、学习率、课程和随机数状态，按原训练机制重开各世界的回合。所有短测里，Actor 五层、Critic 四层和 log_std 均测到梯度，保存点比较确认每层权重、bias 和 log_std 有实际变化。GPU 4,096 的探索标准差均值在 Update 3 为 0.07530 rad。

测试覆盖独立 Actor 输入切片、RSI 完整状态恢复、默认站姿目标、探索幅度、辅助初态不能晋级，以及触发硬 KL 限制时模型和优化器完整回滚。历史 Loco、旧 Mani RSI、旧 Dual-Head 的 CPU 回归测试通过。最终合计 36 项通过、6 项 GPU 单测跳过，GPU 结果来自独立的训练短测。[逐轮梯度和诊断](../results/go2_independent_mani_from_scratch/smoke.json)

### Update 0 与 Update 3 的闭环结果

每个 update 在四个低坡分别测试三个起点，每组 8 个确定性和 8 个采样首回合，最多 10 秒。下表合计每个起点 64 个回合。辅助起点的接触和承载可能直接来自初始状态。

|起点|Update 0 区内首次承载 / 双足承载|Update 3 区内首次承载 / 双足承载|最长保持 0→3|
|---|---:|---:|---:|
|站立|0 / 0|0 / 0|0→0 s|
|接触前|25 / 5|25 / 5|0.06→0.78 s|
|已搭墙|62 / 54|62 / 55|0→0 s|

两节点站立进近分别为 19/64 和 17/64，四坡两只前脚均无高出初态 2 cm 的离地事件。三类起点都没有末段 2 秒成功。短测主要确认实现稳定和模型确实更新。[逐坡、起点、采样与接触指标](../results/go2_independent_mani_from_scratch/smoke_rollouts.csv)

### 确定性首回合画面

相同 15° 站立起点，分别使用 GPU 4,096 短测的 Update 0 和 Update 3。半透明框架是目标构型。截图用于检查启动姿态与回放入口。[Update 3 短视频](../results/go2_independent_mani_from_scratch/update3_standing_15deg.mp4)

|Update 0|Update 3|
|---|---|
|![零更新的 CPU MuJoCo 回放](../results/go2_independent_mani_from_scratch/u000000.png)|![三次更新后的 CPU MuJoCo 回放](../results/go2_independent_mani_from_scratch/u000003.png)|

## 训练与评估命令

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
conda activate go2_unilab
export PYTHONPATH=src:. OMP_NUM_THREADS=1
cli=supermimic.push_elevator.ppo_dual_head_cli
run=logs/go2_independent_mani_low_120min
python -m "$cli" train --independent-mani --mani-course low --backend mjwarp --envs 4096 \
  --minutes 120 --log-dir "$run"
```

训练保存 Update 0、每 10 次更新、末次更新，以及 15、30、60、90、120 分钟节点。恢复时使用 `train --resume "$run/checkpoint.pt" --backend mjwarp --log-dir "$run"`。从零模式只用于新任务。

以下命令逐坡、逐 RSI 起点评估，评估器对每个起点分别运行确定性和采样动作。按键任务不在本实验范围。

```bash
out=$(mktemp -d)
for node in 000000 030min 060min 090min 120min; do
  checkpoint="$run/checkpoint_$node.pt"
  for slope in 15 20 30 40 50 60 70 80 90; do
    starts=(standing)
    if [[ "$slope" -le 70 ]]; then starts+=(pre_contact braced); fi
    python scripts/evaluate_go2_mani_rsi.py "$checkpoint" --slope "$slope" --worlds 32 \
      --seed 2027 --starts "${starts[@]}" --output "$out/${node}_$slope.json"
  done
done
python scripts/summarize_go2_brace_experiments.py eval "$out/by_slope_and_start.csv" "$out"/*.json
```

指标包括引导接近、两脚分别抬升满 2 cm 的计数和高度、沿坡 u 位移、区内首次接触、首次承载、从单足到双足的转化、最长保持与末段连续 2 秒成功，以及头部和小腿碰撞。结构对照需要用同一奖励、初始坡度配比、种子及相同训练预算。历史 E 组提供探索和碰撞的参考，其初始化、学习率与预算都与本次实验不同。

## 120 分钟训练结果

训练正常结束，共 592 次更新，历时 7,204.86 秒。最终保存点为 `checkpoint_000592.pt`，也对应 `checkpoint_120min.pt`。低坡课程覆盖 15°、20°、30°、40°，训练期间无坡度晋级。全程发生一次 PPO 回滚，接触溢出为零。

**最终策略已学会从站立接近并将双前足放入支撑区。确定性动作下能够稳定搭墙。保留训练用的探索噪声时，双脚仍能承载，连续保持几乎消失。**

### GPU 训练日志

|站立回合统计|更新 1–100|更新 493–592|全程|
|---|---:|---:|---:|
|已结算回合|33,555|13,548|106,690|
|曾有双前足区内承载|0|13,070（96.5%）|35,212|
|结束时连续稳定至少 2 秒|0|0|0|
|碰撞|29,487（87.9%）|560（4.1%）|41,854|

双足承载按回合内至少出现一次计数。末段稳定还要求双后足着地、无违规，且滑速及机身线速度和角速度均低于原阈值。[分窗口日志汇总](../results/go2_independent_mani_from_scratch/final_592/standing_training_windows.csv)

### 使用最终权重的闭环回放

CPU MuJoCo，种子 2027，名义场景键为 0.75 m、横偏 0、FL。每坡每种动作模式各 32 个普通站立首回合，最多 10 秒。

|坡度|确定性末段 2 秒成功|确定性最长连续保持|采样末段 2 秒成功|
|---|---:|---:|---:|
|15°|24/32|8.68 s|0/32|
|20°|20/32|8.78 s|0/32|
|30°|3/32|7.60 s|0/32|
|40°|7/32|6.84 s|0/32|
|合计|54/128|8.78 s|0/128|

确定性回放中，119/128 个站立回合曾连续保持至少 2 秒，54/128 个保持到了回合结束。采样回放中，127/128 个站立回合曾达到双前足区内承载，最长合格保持为 0.02 秒。逐坡数据含接触前和已搭墙两类辅助起点及碰撞计数。[逐坡评估](../results/go2_independent_mani_from_scratch/final_592/rollouts_by_slope.csv)

另在 15° 和 40° 做保持条件抽查。对普通站立采样回合中已经满足四足接触要求且无违规的控制步，约 98% 仍超过 0.08 m/s 滑速阈值，机身线速度与角速度也经常超限。相同坡度的确定性回放中，滑速超限占约 7%。两组使用相同的仿真后端。[保持条件诊断](../results/go2_independent_mani_from_scratch/final_592/hold_gates.json)

以上结果覆盖四个低坡与名义场景。确定性闭环成绩、采样闭环成绩和带探索的 GPU 训练成绩分开解读。
