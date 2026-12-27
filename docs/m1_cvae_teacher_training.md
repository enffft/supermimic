# M1 CVAE Command–Latent Teacher

2026-12-26 完成两阶段预训练和 180.6 分钟 SuperMimic 强化学习。2026-12-27 使用固定 20 场 validation 复跑确定性基线、CVAE Best 和 CVAE Final，并对转向步态、同状态接管和固定输入上的运动表示进行诊断。

## 架构

新增 Actor 为 `m1_cvae_command_latent_v1`，旧的确定性 `CommandLatentTeacher` 仍使用原有 checkpoint 合同。

| 模块 | 输入 | 输出 | 参数量 |
|---|---|---|---:|
| Posterior Reference Encoder | 790D deployable condition + 560D normalized future reference | 64D `mu` 和 64D bounded `log_std` | 872,448 |
| Conditional Prior | 790D History、Task、Command condition | 64D `mu` 和 64D bounded `log_std` | 585,728 |
| Motion Reconstruction Decoder | 64D latent | 560D normalized future reference | 460,208 |
| Action Decoder | 780D history、4D Task、6D Command、64D latent | 23D raw action | 604,951 |
| 合计 |  |  | 2,523,335 |

Posterior 的重参数化在 tanh 前进行，KL 使用 Gaussian 参数计算。物理执行和正式 Actor `forward()` 默认采用 `tanh(mu_posterior)`，随机采样仅通过预训练入口的 `--sample-latent` 控制。Posterior 和 Prior 的 `log_std` 都限制在 `[-5, 1]`。

Motion Decoder 只接收 latent。它按腿位置、腿速度、轮速、机械臂位置、机械臂速度、夹爪、重力、线速度、角速度、机身高度、航向平面误差和相对 yaw 分组计算归一化重建损失。

代码入口为 [command_latent_cvae.py](/home/yifeiy/ws_supermimic_sugarv2/src/supermimic/sugarv2/command_latent_cvae.py)。

## Checkpoint 和兼容合同

CVAE checkpoint 使用以下字段。

- `schema` 为 `m1_cvae_command_latent_teacher`
- `architecture_id` 为 `m1_cvae_command_latent_v1`
- `input_contract`、`network_contract`、Posterior、Prior、Motion Decoder 和 Action Decoder 完整 state dict
- `optimizer`、训练步数、KL 配置、数据 identity 和训练指标

`tracking_model_train.py` 现在支持显式选择 `--actor-architecture deterministic|cvae`，并支持 `--cvae-init`。评估入口根据 checkpoint 的 `architecture_id` 创建对应 Actor。旧 checkpoint 仍按原确定性合同加载，错误的架构、输入合同和网络合同会明确失败。

SuperMimic 想象链路继续使用统一的 `actor(history, task, command, future)` 接口。Critic 依赖的 `normalize_reference()` 由 CVAE Actor 提供。PD、Motor23、reference jaw、辅助抓取、物理边界和 World Model 接口没有改变。

相关代码见 [tracking_control.py](/home/yifeiy/ws_supermimic_sugarv2/src/supermimic/sugarv2/tracking_control.py)、[tracking_model_train.py](/home/yifeiy/ws_supermimic_sugarv2/src/supermimic/sugarv2/tracking_model_train.py) 和 [m1_supermimic_training.py](/home/yifeiy/ws_supermimic_sugarv2/scripts/m1_supermimic_training.py)。

## 数据及监督预训练

使用 `m1_command_latent.py prepare` 从已验证参考时钟的物理专家档案重建当前 78D observation、6D Command、560D reference 合同的监督样本。原始档案是 `student_bc.VE5O70DU/demos` 及 `student_disturbance.10nHtjvN` 的 light/standard train、validation 回放。动作监督来自档案的 Motor23 与 Dynamics 逆变换。新滚动 Bank 用于初始化执行合同及 RL，预训练标签来自上述历史档案。

| 分割 | 样本数 |
|---|---:|
| Train | 12,016,745 |
| Validation | 1,514,802 |
| Test | 501,838 |
| 总计 | 14,033,385 |

| 阶段 | Steps | LR | Action 权重 | 耗时 | Best step |
|---|---:|---:|---:|---:|---:|
| 表征 | 10,000 | 3e-4 | 0 | 约 81.4 分钟 | 10,000 |
| 联合监督 | 5,000 | 1e-4 | 1 | 约 43.2 分钟 | 4,900 |

两阶段均为 AdamW、batch 2048、梯度裁剪 1.0、KL 权重 1e-4 至 1e-3、warmup 2000 steps。第二阶段从第一阶段 Best 初始化。每 100 步在 validation 抽取 8 个 batch，Best 按 Posterior 和 Prior 的均值重建损失之和选择，第二阶段额外计入分组动作损失。选模依赖定期重采样的 validation batch。原入口仅为 NumPy 采样器设置 seed，重跑的网络初始化和重参数化采样可有差异。

| 周期 validation 读数 | Posterior motion MSE | Prior motion MSE | KL/维 | Action loss |
|---|---:|---:|---:|---:|
| 表征 Best/Final | 1.046e-4 | 1.282e-4 | 0.0213 | — |
| 联合 Best | 1.124e-4 | 1.341e-4 | 0.0183 | 3.882e-4 |
| 联合 Final | 1.163e-4 | 1.452e-4 | 0.0249 | 6.513e-4 |

Final 行使用对应步的 `training.json`。这一版预训练脚本将 Best 的指标写进 Final checkpoint 元数据，因此复核 Final 指标应读取逐步日志或重新评估。历史目录内保留所有权重。

## 强化学习

128 环境端到端短测完成 24 次 WM 更新、1 次 Actor 更新和 20 次 Critic 更新。正式运行使用 2048 环境、50 Hz、300 warmup cycles、H8 WM、H32 Actor、`tracking_only_v1`、Actor bootstrap 0，仅使用原 SI OU 动作噪声。World Model、Critic 和 Replay 使用新初始化。旧 RSI pool 因合同不同被拒绝，正式运行使用出生状态和在线 Difficult RSI。RL 只优化原过程回报。

预热结束时已收集 614,400 条有效真实转移，完成 1,172 次 WM 更新，WM 有效预测数为 19,163,123。最终共 10,149 cycles、20,785,152 条有效真实转移、40,568 次 WM 更新、9,849 次 Actor 更新和 196,980 次 Critic 更新。四场开发集从 0/4、0/10 提升至 4/4、10/10。Best 按覆盖率修正跟踪分数选出，开发集四个布局也包含在本次固定 20 场复跑中。

| 权重 | 文件（相对于 `logs/m1_multiball/`） |
|---|---|
| 阶段一 Best / Final | `cvae_representation_pretrain_20261226_121942/{best,final}.pt` |
| 阶段二 Best / Final | `cvae_joint_pretrain_20261226_134138/{best,final}.pt` |
| RL Best，block 9851 | `cvae_teacher_rl_20261226_143320/best/teacher.pt` |
| RL Final，block 10149 | `cvae_teacher_rl_20261226_143320/final/teacher.pt` |
| RL 全量恢复 | `cvae_teacher_rl_20261226_143320/checkpoints/block_00009851/state.pt` 和 `cvae_teacher_rl_20261226_143320/final/state.pt` |

[训练曲线](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/training_curves.png) · [RL 开发集时间序列](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/rl_development_curve.json) · [RL 运行记录](../logs/m1_multiball/cvae_teacher_rl_20261226_143320/summary.json)

## 固定 20 场闭环对照

使用 rolled Bank、validation、seed 731、每种球数五场。三组的 episode ID、参考标识、Controller、reference jaw、PD 和抓取协议一致。RMSE 是 20 场逐场 RMSE 的算术平均。

| 指标 | 确定性基线 | CVAE Best | CVAE Final |
|---|---:|---:|---:|
| 完整任务成功 | 20/20 | 19/20 | 20/20 |
| 辅助捕获 | 50/50 | 50/50 | 50/50 |
| 投放 | 50/50 | 49/50 | 50/50 |
| TCP RMSE（mm） | 6.23 | 7.74 | 8.00 |
| 底盘 XY RMSE（mm） | 5.89 | 5.70 | 7.02 |
| 腿部 RMSE（rad） | 0.01074 | 0.00960 | 0.00906 |
| 机械臂 RMSE（rad） | 0.00510 | 0.00518 | 0.00485 |
| 跌倒／掉球 | 0／0 | 0／0 | 0／0 |

Best 在布局 82 的第三球完成了捕获，终止于 `placement_timeout`。Final 达到基线任务成功率，平均 TCP 误差仍高约 28%。完整任务复播优先使用 Final，Best 保留为跟踪排序选出的 checkpoint。[基线逐场数据](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/baseline/results.json) · [Best 逐场数据](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/best/results.json) · [Final 逐场数据](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/final/results.json)

### 旋转步态

在布局 541、588、514，按原参考时钟选择命令 yaw 速度绝对值至少 0.20 rad/s 的 4,175 个控制步。步态分母限定为其中参考有摆动计划的 3,223 步。实际摆动需同时满足 MuJoCo 无轮地接触与轮胎几何净空超过 3 mm。Yaw RMSE 按样本汇总，侧滑 RMSE 按三场取均值。

| 指标 | 确定性基线 | CVAE Best | CVAE Final |
|---|---:|---:|---:|
| 转向 yaw RMSE（°） | 0.173 | 0.101 | 0.100 |
| 转向 yaw 速度 RMSE（rad/s） | 0.0288 | 0.0224 | 0.0225 |
| 对角支撑占比 | 73.2% | 71.9% | 71.1% |
| 摆动召回 | 77.4% | 74.4% | 73.5% |
| 四轮接地占比 | 10.2% | 13.2% | 14.9% |
| 接地轮轴侧滑 RMSE（mm/s） | 15.3 | 18.2 | 17.0 |

CVAE 保留了这三场的对角步态，转向更准，摆动略少，接地侧滑略大。[步态原始统计](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/gait.json) · [Best 541 完整回放](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/gait_best/episode_541.mp4) · [Best 588 完整回放](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/gait_best/episode_588.mp4)

### 运动表示与 Conditional Prior

按分片样本占比分别在 train 和 validation 无放回抽取 32,768 个专家状态，各版本共用样本和 Prior 采样噪声。下表为 validation。重建 MSE 按归一化后的 12 个物理组等权汇总。Action RMSE 对比固定归档动作，衡量动作迁移差异。

| 指标 | 表征 Best | 联合 Best | RL Best | RL Final |
|---|---:|---:|---:|---:|
| Posterior 均值重建 MSE | 1.067e-4 | 1.133e-4 | 4.871e-2 | 4.927e-2 |
| Prior 均值重建 MSE | 1.320e-4 | 1.379e-4 | 1.379e-4 | 1.379e-4 |
| Prior 采样重建 MSE | 1.56e-4 | 1.65e-4 | 1.65e-4 | 1.65e-4 |
| 高斯 KL/维 | 0.0216 | 0.0207 | 140.27 | 141.19 |
| Posterior 腿位置重建 RMSE（rad） | 0.0152 | 0.0159 | 0.1864 | 0.1883 |
| Posterior 轮速重建 RMSE（rad/s） | 0.0855 | 0.0906 | 2.0172 | 2.0305 |
| Posterior 臂位置重建 RMSE（rad） | 0.0056 | 0.0056 | 0.3728 | 0.3741 |
| Posterior 参考机身线速度重建 RMSE（m/s） | 0.0049 | 0.0051 | 0.1163 | 0.1168 |
| Prior 均值轮速动作 RMSE（rad/s） | — | 0.048 | 3.241 | 3.254 |

表征 Best 用零 latent 重建的 MSE 为 0.05543，比使用 Posterior 均值高约 519 倍，Motion Decoder 在该样本集上依赖 latent。9,845 条转向输入的 Posterior 重建 MSE 同样从联合 Best 的 1.25e-4 升至 RL Best 的 0.0378。

逐张量比对确认 RL Best 和 Final 的 Prior、Motion Decoder 与联合预训练 Best 完全一致，Posterior 和 Action Decoder 已改变。RL 恢复了闭环跟踪，原 Prior 仍能重建预训练运动，但其输出与 RL 后 Action Decoder 的配对已失效。现有 RL checkpoint 适合用完整 Posterior 作 Teacher 评估。直接使用现有 Prior 进入正式 Student 蒸馏的验收条件尚未达到，需先验证重新对齐后能否恢复固定输入动作与闭环能力。[各阶段分组重建、动作误差及潜变量统计](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/latent/results.json)

### 偏离状态接管

用旧审计保存的真实 Student 状态做同状态接管，比较确定性基线和 CVAE Best。保留原参考时钟、历史、上次动作、抓取交互和 episode elapsed。复核快照张量时允许最多 1e-6 数值误差，History 要求逐张量一致。原快照的 MuJoCo 积分时钟和求解器 warmstart 仍无法恢复。每类最多三个不同布局。

| 起点 | 判据 | 确定性基线 | CVAE Best |
|---|---|---:|---:|
| 转向偏离（789、741） | 完成首球抓取抬升 | 2/2 | 2/2 |
| 抓取前偏离（541、352、789） | 完成首球抓取抬升 | 3/3 | 3/3 |
| 持球 TCP 偏离超过 75 mm（541、741、82） | 完成当球投放 | 1/3 | 2/3 |

转向接管后 1 秒，CVAE Best 的两场底盘 XY 偏差分别从 30.1、27.0 mm 降至 19.9、16.2 mm，基线降至 21.7、21.4 mm。持球场景 741 由基线掉球变为 Best 成功投放，两者在 82 均掉球。该小样本验证了相应快照的实际纠偏结果，整体持球恢复率仍需更大样本测量。[逐快照初始偏差、1 秒误差及终止原因](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/recovery.json)

## 复现命令

以下命令使用新的输出目录。正式 RL 的展开命令保存在该次运行目录的 `command.txt`，可通过 [训练启动脚本](../scripts/run_m1_cvae_teacher.sh) 重跑。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

logs=logs/m1_multiball
roll="$logs/phase_replay_teacher_20261221_193804"
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
dynamics="$logs/learned_dynamics.c0ZwdiEw/fit/frame/best.pt"
data="$logs/cvae_teacher_pretrain_data_20261226_121005"
rl="$logs/cvae_teacher_rl_20261226_143320"
out="$(mktemp -d "$logs/cvae_recheck.XXXXXXXX")"

# Rebuild the supervised dataset only when a new copy is needed.
# python scripts/m1_command_latent.py prepare --controller "$controller" \
#   --dynamics "$dynamics" --labels "$logs/learned_dynamics.c0ZwdiEw/labels" \
#   --output "$out/data"

pretrain=(--controller "$controller" --dynamics "$dynamics" --clean "$roll/rolled_bank"
          --data "$data" --batch-size 2048 --seed 731 --kl-warmup-steps 2000
          --validation-batches 8 --validation-every 100)
python -u scripts/m1_cvae_pretrain.py "${pretrain[@]}" --output "$out/representation" \
  --steps 10000 --learning-rate 3e-4 --action-weight 0
python -u scripts/m1_cvae_pretrain.py "${pretrain[@]}" --output "$out/joint" \
  --steps 5000 --learning-rate 1e-4 --action-weight 1 \
  --init-checkpoint "$out/representation/best.pt"

for model in baseline best final; do
  checkpoint="$rl/$model"
  if [[ "$model" == baseline ]]; then
    checkpoint="$roll/teacher_2/best"
  fi
  python scripts/m1_supermimic_training.py evaluate --controller "$controller" \
    --clean "$roll/rolled_bank" --checkpoint "$checkpoint" --output "$out/$model" \
    --split validation --per-count 5 --seed 731 --device cuda
done
```

固定输入诊断、步态与接管的复现脚本保存在本次评测目录。[固定输入](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/diagnose_latent.py) · [步态](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/evaluate_gait.py) · [接管](../logs/m1_multiball/cvae_teacher_evaluation_20261227_163203/evaluate_recovery.py)

## 回归测试

CVAE、Command–Latent、Student DAgger、tracking validity 和 SuperMimic 定向回归共 50 项通过。

```bash
python -m pytest -q tests/test_m1_cvae_command_latent.py \
  tests/test_m1_command_latent.py tests/test_m1_student_dagger.py \
  tests/test_m1_tracking_validity.py tests/test_m1_supermimic_tracking.py
```
