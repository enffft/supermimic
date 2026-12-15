# Go2W Blind 结构化 World Model 与 Critic 预训练报告

日期：2026-12-15（Asia/Shanghai）
分支：`experiment/go2w-reference-reproduction`
固定参考源码：`9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`

## 结论

已完成 2048 环境 WM 预训练至全局 5000 轮，并在冻结 Actor 下完成 1000 轮有效 Critic 预训练。最终完整候选 Checkpoint 已保存到 `artifacts/go2w_reference_reproduction/release/structured_pretrained/model.pt`，包含 Actor、WM、Critic、Target Critic、优化器、地形课程和自适应采样状态。Actor 与 105k Release 的参数及归一化 state 逐位一致，Actor optimizer 更新数为 0。

按照用户最新指示，本次在 Critic 完成后停下；没有运行 H32 Actor backward 验收，没有开始 Actor optimizer 更新或正式联合训练。WM 的开放环状态拟合已可用，但小型动作扰动诊断显示侧移和 yaw 的动作响应仍弱，碰撞正例也不足，因此本报告不宣称可以直接安全释放 Actor。等待用户明确说开始后再处理 Actor 训练；该指示不会被默认成当前已授权。

## 修复与执行路径

- 捕获的真实 Replay Batch 在 compiled 多步 WM BPTT 中曾产生非有限状态/位姿梯度；同一 Batch 的 eager BPTT 梯度有限。无法把问题归到唯一底层算子。最终采用 queued + FP32，WM 和 Critic 学习留在 eager，H32 imagination 使用已验证的 compiled 路径。未 detach 必要动力学梯度、未用 `nan_to_num`，安全拒绝检查保持开启。原故障 Batch、2048 环境 WM smoke 和最终 H32 imagination 执行路径均有记录。
- 修复结构化监督目标与积分的机身/世界坐标系不一致：速度端点分别旋到世界系再积分平面位移。`_rotate_gravity()` 使用小角度稳定 SO(3) Rodrigues 系数；零/极小旋转及不同姿态梯度检查通过。
- 修复 frozen Actor 的 `accumulated_actor(..., update_actor=False)`：Critic-only 路径不构建 Actor 反传、不执行 Actor optimizer.step，并完整拼接 microbatch Critic inputs/targets。Critic 路径小型测试和正式 1000 轮运行通过。
- 修复 evaluator 在记录首次终止转移后对终止行 reset 的处理，避免后续窗口污染；碰撞分类有效掩码与动力学掩码分开。
- 复用同一预测状态内的高程基准、terrain scan 和轮 FK 中间量；时间步变化后仍重新查地形。动态 FK 与 MuJoCo 选定快照最大轮碰撞中心差约 `6.1e-10 m`、轮底差小于 `4.2e-8 m`。
- Critic 运行实际未生成逐轮 `value_diagnostics.jsonl`：启动时 wrapper 接受了参数，但未传入内层 Learner Namespace。此传播错误现已在源码修复并通过 materialization/parser 检查；正式运行数据不伪装为已经包含该曲线。完成后对 256 个固定真实起点做了 H32、无 Actor 反传、所有 optimizer 更新设为 no-op 的价值读数对比。

主要代码位置：`tools/go2w_reference/post_training.patch`、`training_accumulation.py`、`training_acceleration.py`、`train.py`、`training_metadata.patch`、`evaluate_world_model.py`。

## WM 训练与评测

配置保持 2048 环境、WM window/batch/microbatch `8/2048/2048`、每轮 4 次更新、FP32、queued。固定 105k Actor 采集，5000 环境轮累计 `10,240,000` 条真实 transition；Checkpoint 计数为 `19,944` 次 WM optimizer 更新。Critic 阶段又继续更新 WM 至累计 `25,116` 次；其中 Critic 阶段新增 2,662,400 条真实 transition。

固定 seed 2026 的评测使用 256 环境，覆盖平地前进/侧移/旋转、上下楼、平台进出、粗糙地形和斜坡各 32 个环境；每个窗口前先运行真实运动，再以真实初始状态和记录动作做 H1/H8/H32 开放环预测。H32 有 1021 个有效窗口，全部预测状态有限。核心汇总如下，逐轴 RMSE、关节、接触力和分场景结果见 `data/wm_prediction_comparison.json`。

| Horizon | vx MAE | vy MAE | wz MAE | 平面位移 MAE | 四轮平均角速度 MAE | 接触分类准确率 |
|---|---:|---:|---:|---:|---:|---:|
| H1 | 0.0034 m/s | 0.0041 m/s | 0.0161 rad/s | 0.17 mm | 0.276 rad/s | 97.5% |
| H8 | 0.0146 m/s | 0.0151 m/s | 0.0631 rad/s | 2.47 mm | 0.597 rad/s | 97.5% |
| H32 | 0.0359 m/s | 0.0263 m/s | 0.0996 rad/s | 20.6 mm | 1.052 rad/s | 96.4% |

低速偏差分别为：H1 `vx +0.00036 m/s, vy -0.00058 m/s, wz +0.00261 rad/s`；H8 `+0.00413, -0.00650, +0.04886`；H32 `+0.01383, -0.01175, +0.07550`。H32 yaw MAE 为 `0.0460 rad`，世界高度 MAE `2.12 mm`，相对地形高度 MAE `2.18 mm`，平均关节位置 MAE `0.0203 rad`，平均腿速 MAE `0.107 rad/s`，四轮接触力逐轴/逐轮平均 MAE `3.51 N`。轮速误差从早期 8 rad/s 量级明显降到 H8 约 `0.60 rad/s`、H32 约 `1.05 rad/s`；不同评测批次与口径不完全相同，此处不作严格同批差值声明。

同轨迹小扰动诊断并未全部通过：前进 H8 cosine `0.992` 但 response ratio `0.48`（低估响应）；台阶接近 cosine `0.878`、ratio `1.59`；侧移仅 1 个有效比较，cosine `-0.314`、ratio `0.021`；yaw 2 个比较，cosine `0.114`、ratio `0.390`。这是有限样本诊断，但足以说明不能仅凭 replay 状态拟合就认定动作梯度可信。

碰撞分类评测保留首次有效终止转移，但正例只有 light `3`、severe `3`，两类都 `TP=0, FN=3`。负例各 `43,224`，BCE 约 `0.0009`；极低 BCE 来自严重类别不平衡，召回未获得充分验证，不能宣称碰撞头已经可靠。

## Critic 预训练

恢复 WM 5000 Checkpoint 后重新构建 Replay 300 轮，再运行 1000 轮有效 Critic 更新。使用 70% uniform / 30% adaptive 机制，未观察到 uniform fallback；WM 保持训练。最终有 `20,000` 次 Critic minibatch optimizer 更新、`1,000` 次 Target Critic soft update、`25,116` 次累计 WM 更新、0 次 Actor 更新、0 次非有限更新。首个记录的 Critic loss 为 `0.0852`，末轮为 `0.0232`；这只是训练损失，不单独作为价值可靠性的证据。

同一固定 256 个起点、H32 imagination、4096 个价值样本的 no-step 诊断：训练前 target mean/std `0.928/0.428`、prediction mean/std `0.093/0.121`、TD RMSE `0.930`、explained variance `0.083`；训练后为 `6.287/0.792`、`6.274/0.708`、`0.295`、`0.862`。输出仍有明显状态方差，未退化为常数。目标分布随 WM 与 Target Critic 变化，因此这是有限的自洽性检查，不是独立回报基准。

## 性能

稳定 profile：WM-only `2,877 transitions/s`、中位每轮 `711.8 ms`、WM update 中位 `113.4 ms`；WM+Critic `2,311 transitions/s`、中位每轮 `886.2 ms`、WM update `115.8 ms`、H32 imagination forward `22.8 ms`、Critic phase（含 batch preparation）`73.5 ms`。WM-only / Critic run 的稳定样本分别为 1,697 / 997 轮。Torch 峰值 allocated/reserved 分别约 `2,665/2,732 MiB` 与 `2,670/3,086 MiB`；Critic run 观测到的设备级使用峰值约 `7,026 MiB`，包含其他进程占用。

旧 V8 full training 历史值约 `4,049 transitions/s`、`7,055 MiB`，但含 Actor 更新且工作负载不同，不能视作同口径优化前后比较。当前主要 WM 开销是每轮 4 次真实 batch 上的 eager 多步前向/反向；Critic 阶段另有 H32 imagination 和 20 个 Critic minibatch 更新。没有为吞吐降低 batch、更新数或时域。

## 冻结与交付

- 105k Release → WM 5000 → Critic 6300 的 Actor 全 state dict（参数与 norm buffers）逐位一致；对应保存点检查通过。
- 最终模型包含 Actor、WM、Critic、Target Critic、三个 optimizer 状态、课程状态和 adaptive sampler 状态；所有网络 tensor 均为有限值。Actor optimizer 状态为空、Actor 更新 `0`。
- 最终 Checkpoint：`artifacts/go2w_reference_reproduction/release/structured_pretrained/model.pt`，SHA-256：`ffb92e24bcccfed524f0ee1159cc74f0d4e726e580aefed23c12028bf0166edd`。
- WM 训练目录：`artifacts/go2w_reference_reproduction/training/structured_wm_pretraining_continue_20261215T2053Z/`；Critic 训练目录：`artifacts/go2w_reference_reproduction/training/structured_critic_pretraining_20261215T2121Z/`。原始训练日志和评测输出留在 artifacts，不提交 Git。
- **联合训练状态：未启动。** 依据用户要求等明确授权；并保留动作响应及碰撞分类覆盖的限制，不把“预训练完成”写成“联合训练已验收”。没有启动正式训练进程、没有 PID 或 tmux session。

机器可读结果：`data/wm_pretraining_summary.json`、`data/wm_prediction_comparison.json`、`data/critic_pretraining_summary.json`、`data/pretraining_performance.json`、`data/joint_readiness.json`。
