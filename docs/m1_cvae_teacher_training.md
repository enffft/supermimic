# M1 CVAE Command–Latent Teacher

本轮完成了新的 CVAE Command–Latent Teacher 代码、第一阶段表示预训练入口、可选 Action Decoder 监督预训练、SuperMimic Actor 架构选择和回归测试。按照本轮范围，未启动完整 SuperMimic 强化学习训练，也未启动 Student DAgger。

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

## 预训练入口

[m1_cvae_pretrain.py](/home/yifeiy/ws_supermimic_sugarv2/scripts/m1_cvae_pretrain.py) 使用现有验证过的 78D observation、4D Task、6D Command 和 560D reference 数据。第一阶段默认优化 Posterior、Conditional Prior 和 Motion Decoder。

```text
L_representation = L_motion + beta * L_KL
```

通过 `--action-weight` 可以加入 Action Decoder 监督。

```text
L_pretrain = L_representation + action_weight * L_action
```

Action Loss 使用现有物理组尺度，腿、轮、臂和 Jaw 等权汇总。它不改变正式 Teacher 的 reference jaw 执行合同。

## 已运行的第一阶段 smoke

使用已有 `command_latent_history_smoke` 数据，数据包含 64 条当前输入合同样本。运行了 8 个表示预训练 step，GPU 数据流、KL、重建梯度、checkpoint 保存和 checkpoint 加载均通过。

结果从 step 1 到 step 8 如下。

| 指标 | step 1 | step 8 |
|---|---:|---:|
| 总损失 | 0.13852 | 0.13033 |
| Motion Loss | 0.13852 | 0.13033 |
| KL | 2.34e-6 | 2.34e-5 |
| KL 权重 | 1e-4 | 1e-3 |

Smoke 输出保存在 [cvae_representation_smoke](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_representation_smoke_20261224_181743)。其中 [best.pt](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_representation_smoke_20261224_181743/best.pt) 和 [training.json](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_representation_smoke_20261224_181743/training.json) 仅为本地 smoke 产物，没有加入 Git。

另外运行了 2 个 joint pretraining step，确认 Action Decoder 监督和四个动作组指标可以反向传播。

| 指标 | step 1 | step 2 |
|---|---:|---:|
| 总损失 | 0.29569 | 0.27242 |
| Action Loss | 0.15725 | 0.13526 |
| 腿组 Action Loss | 0.13570 | 0.11111 |
| 轮组 Action Loss | 0.45586 | 0.40132 |
| 臂组 Action Loss | 0.03736 | 0.02859 |

Joint smoke 输出保存在 [cvae_joint_pretrain_smoke](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_joint_pretrain_smoke_20261224_183002)。这些短运行只验证实现和梯度路径，不能作为完整训练收敛结果。

## 数据和历史资产

表示预训练入口兼容当前 `train/validation/test` 分割和现有 reference normalization。默认建议使用最新滚动 Bank 和真实专家数据。旧 Teacher、Student、Controller、Dynamics、Motion Bank 及此前实验目录均未修改。

## 回归测试

新增测试覆盖 Posterior/Prior 维度、`log_std` 边界、Gaussian KL、Motion Decoder 重建梯度、Prior 梯度和 Action Decoder 四组监督。

执行结果为 33 passed。

```bash
python -m pytest -q \
  tests/test_m1_cvae_command_latent.py \
  tests/test_m1_command_latent.py \
  tests/test_m1_student_dagger.py \
  tests/test_m1_tracking_validity.py
```

测试文件见 [test_m1_cvae_command_latent.py](/home/yifeiy/ws_supermimic_sugarv2/tests/test_m1_cvae_command_latent.py)。

## 本轮未执行的部分

完整 2048 环境 SuperMimic 强化学习训练没有启动。没有生成 RL Best、Final 或恢复 checkpoint，因此本报告不提供新的 Teacher 闭环成功率、World Model warm start 结果或正式训练曲线。下一轮可以使用 `--actor-architecture cvae --cvae-init <pretrain/best.pt>` 接入已有训练链路，再单独进行 World Model warm start 和短训验收。
