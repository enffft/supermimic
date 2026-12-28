# M1 CVAE Teacher 联合续训与 Student Encoder 替换结果

正式训练用时 180.01 分钟，另有 163.14 秒 World Model 预热及 Critic 校准。完成 11,915 次 Actor 更新和 25,016,320 条真实 MuJoCo 转移。训练每 30 分钟保存完整状态，六个 checkpoint 均保留。所有验证在训练结束后执行。[训练与迁移合同](m1_cvae_teacher_transfer.md) · [联合训练曲线](results/m1_cvae_teacher_transfer/training_curves.png)

## Teacher 闭环

原 Teacher 在新库零样本验证完成 18/20 场、投放 48/50。两个失败均在最后一球投放超时。冻结 Posterior 和 Action Decoder 的表征修复保持了原来的执行结果。新库的 30、60、90、120、150、180 分钟 checkpoint 分别完成 20、20、20、19、19、20 场。120 和 150 分钟分别在布局 730960 和 730881 的最后一次投放超时。

Best 采用预设多球任务排序。90 和 180 分钟都完成 20 场并投放 50 球，90 分钟的归一化跟踪综合误差较低。Final 的新库底盘 XY 和 TCP 误差更低，Best 的航向与腿部误差更低。

| 验证集 | Posterior Teacher | 完整成功 | 投放 | 底盘 XY RMSE | TCP RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| 新库 | 原 Teacher／表征修复 | 18/20 | 48/50 | 8.17 mm | 10.32 mm |
| 新库 | Best | 20/20 | 50/50 | 6.15 mm | 7.55 mm |
| 新库 | Final | 20/20 | 50/50 | 5.62 mm | 6.86 mm |
| 旧库 | 原 Teacher／表征修复 | 20/20 | 50/50 | 7.02 mm | 8.00 mm |
| 旧库 | Best | 20/20 | 50/50 | 11.03 mm | 11.01 mm |
| 旧库 | Final | 19/20 | 48/50 | 11.84 mm | 11.46 mm |

新库转向期间，原 Teacher、Best、Final 的对角支撑占比分别为 59.6%、60.6%、61.5%，接地轮横向滑移 RMS 分别为 19.36、19.00、21.18 mm/s。旧库 Best 保持完整投放，TCP 误差和转向侧滑 RMS 增大。逐球抓取、抬升、投放、任务时长与跟踪统计见[结构化结果](results/m1_cvae_teacher_transfer/summary.json)。

## Conditional Prior

新库和旧库的确定性 Prior 闭环中，Best 和 Final 均为 0/20 场、0/50 投放。新库上 Best 有一次辅助捕获，随后安全抬升超时，其余 19 场均在首球抓取等待超时。Final 的 20 场均在首球抓取等待超时。所有组均使用同一个回合对应 Teacher 的 Action Decoder 和 reference jaw。

采用来自原 Teacher 在新验证布局上的 21,788 条真实样本。本节从中固定抽样 8,192 条，以 Posterior/Prior 的 tanh 均值重建未来参考。

| 权重 | Posterior MSE | Prior MSE | Gaussian KL/维 | 确定性 latent MSE |
| --- | ---: | ---: | ---: | ---: |
| 原 Teacher | 0.044228 | 0.003889 | 178.150390 | 0.911946 |
| 表征修复 | 0.000037 | 0.000054 | 0.003975 | 0.000062 |
| Best 90 分钟 | 0.000315 | 0.006089 | 0.286704 | 0.039288 |
| Final 180 分钟 | 0.000231 | 0.001847 | 0.011538 | 0.025037 |

表征修复后的固定输入精度在联合训练中部分丢失。Final 的 Posterior、Prior 分别有 100% 和 96.68% 的 log_std 元素达到上限。两者平均标准差分别为 2.718 和 2.699，修复后分别为 0.508 和 0.509。相对修复，Final 的 pre-tanh 均值 MSE 从 0.000242 升到 0.097571，同时 Gaussian KL 仍为 0.011538。确定性 Posterior 的跨样本 latent 方差仍约 0.282，修复后为 0.268。附加噪声采样诊断中，Final 的 Posterior/Prior 重建 MSE 分别升到 0.0810 和 0.0824。正式闭环使用确定性均值。[方差与采样诊断](results/m1_cvae_teacher_transfer/validation_variance_audit.json)

出生首步，两条分支在同一物理输入下的 latent MSE 都是 0.0256。随后在各自访问的实际状态上，始终分别用 Posterior 和 Prior 查询同一个状态。

| 物理时间 | Posterior 路径 latent MSE | Prior 路径 latent MSE | Posterior 路径 TCP RMSE | Prior 路径 TCP RMSE |
| --- | ---: | ---: | ---: | ---: |
| 0–1 秒 | 0.0132 | 0.4769 | 2.42 mm | 26.51 mm |
| 1–3 秒 | 0.0254 | 0.7523 | 4.14 mm | 88.43 mm |
| 3–5 秒 | 0.0282 | 0.9314 | 5.25 mm | 245.24 mm |

完整新库回放中，Final 在 Posterior 路径上的同状态 latent MSE 为 0.0234，在 Prior 路径上为 1.0777。初始误差在闭环中迅速累积，且发生在第二球衔接之前。宽分布与均值控制误差并存，以上数据尚不足以单独判定两者之间的因果关系。[前五秒误差曲线](results/m1_cvae_teacher_transfer/prior_prefix.png)

在第二球接近至抓取的固定物理状态中，比较不同布局的近邻，归一化 History、Task、Command 距离取相同的最近四分位数。原 Teacher、Best、Final 的 Posterior latent RMS 差异依次为 0.0216、0.0297、0.0355，轮速目标 RMS 差异为 0.136、0.158、0.187 rad/s。

## 接入此前的 Student Encoder

对同一批新库验证布局，直接用 Student 的 790D Encoder 替换 Teacher Prior。核对输入归一化缓冲区、Controller、动作接口与原 Teacher 来源。冻结解码器全程保留指定 checkpoint 的原权重。编码取 tanh 均值，夹爪保持 reference jaw。

| Encoder | Action Decoder | 完整成功 | 投放 | 第二球投放 | TCP RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Best8467 | 原 Teacher | 3/20 | 3/50 | 0/15 | 72.90 mm |
| Best8467 | 新 Best | 0/20 | 0/50 | 0/15 | 287.06 mm |
| Best8467 | 新 Final | 0/20 | 0/50 | 0/15 | 532.35 mm |
| 固定纠偏 Best2400 | 新 Final | 1/20 | 1/50 | 0/15 | 347.90 mm |

在同一批 8,192 条固定真实输入上，Best8467 与原、新 Final Posterior 的 latent MSE 分别为 0.00369 和 0.05450。固定同一个 Best8467 latent，只更换原、新 Final Action Decoder，腿、轮、臂目标差分别为 0.03053 rad、0.92570 rad/s、0.04122 rad。实际接管结果和固定输入都显示直接复用旧 Encoder 会跨越已变化的 latent 与动作映射。[逐场替换结果及动作诊断](results/m1_cvae_teacher_transfer/encoder_swap.json)

Best 可提供新参考库的专家监督，确定性 Prior 和旧 Student Encoder 的直接接入都未通过闭环验收。实验只使用现有仿真任务、命令及参考夹爪接口。

## 交付与复跑

本地实验目录为 `logs/m1_multiball/cvae_teacher_transfer_20261228_104101`。完整恢复点位于 `rl/best/state.pt` 和 `rl/final/state.pt`，对应 `block_00006237` 与 `block_00012215`。同目录的 `teacher.pt` 为推理导出。`train.command.sh` 保存实际训练命令，`encoder_swap/run.sh` 保存接入命令，训练后评测导出位于 `evaluation/`。

四球布局 730200 的回放均为同一布局和实时参考时钟。`evaluation/video_source_posterior`、`evaluation/video_best_posterior`、`evaluation/video_best_prior` 和 `encoder_swap/video_best8467_final` 中的 `reference_vs_physical.mp4` 分别对应原 Teacher、续训 Best、续训 Best Prior 和 Best8467 Encoder＋新 Final Decoder。

```bash
python scripts/evaluate_m1_cvae_encoder_swap.py \
  --controller "$controller" --clean "$run/catalog" \
  --source-teacher "$old_teacher" --student "$student_best8467" \
  --checkpoint "$run/rl/final/teacher.pt" --output "$new_swap_output"

python scripts/audit_m1_cvae_transfer_variance.py \
  --controller "$controller" --run "$run" \
  --data "$run/evaluation/fixed_physical" --source "$old_teacher" \
  --output "$new_variance_audit"
```
