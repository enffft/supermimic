# Go2W Precision Motion Prior V2

开发工作区位于 `/home/yifeiy/ws_go2_unilab/Uni-SuperMimic-torque-motion`。基线为 `acf0be7c6a5b903058278913dbbf06d70632ede8`，正式数据由 `cc5db320d56ba77c5a483856ac5d6a2ae03f64fb` 生成。两次改动均基于目标分支 `experiment/go2w-motion-prior` 的代码，使用独立 detached worktree。

## 接触加载与离线数据

继续使用原先的 `synthesize`、对角接触规划、解析 IK、轮几何接触点和 MuJoCo 刚体逆动力学。短轨迹先在两侧各生成 0.40 s 上下文。加速度和接触权重计算后再同步截取。加载和卸载各占 0.04 s，权重使用 smootherstep。每轮法向承载范围为

```text
0 <= Fz_i <= contact_weight_i * 0.8 * mg
```

Fast Path 与 OSQP 共用法向上界、保守摩擦锥和电机力矩约束。腾空轮的接触力恒为零。保留原有平衡残差、力正则和跨帧接触力变化项。力矩标签保留未裁剪的 `b_joint - passive_joint - J_joint.T @ f`。对角组之间保留至少 0.08 s 双组支撑，给接触加载和卸载留出时间。

63 条相同运动学轨迹的对照结果如下。跨轨迹均值按条计，最大值取自该对照样本。

| 指标 | 二值承载 | 连续承载 |
| --- | ---: | ---: |
| 接触切换最大单步力矩跳变，Nm | 20.77 | 9.58 |
| 逐条切换最大跳变的均值，Nm | 17.72 | 4.76 |
| 逐条全段力矩变化率 P95 的均值，Nm/s | 147.10 | 165.49 |
| 逐条归一化基座残差 P95 的均值 | 0.06600 | 0.06600 |
| 逐条有效力矩比例的均值 | 99.03% | 99.08% |

连续承载降低了切换处的最大跳变，同时全段变化率 P95 有所上升。完整 100k 数据中的最大切换跳变为 18.14 Nm，包含困难命令与被标记拒绝的样本。原始对照汇总位于 `runs/go2w_apt_motion_pilot/ab.json`。

单轴指令使用 0.01 间隔的整数网格，耦合及转换使用分层随机采样。名义范围为 vx −0.50～1.00 m/s、vy −0.50～0.50 m/s、wz −1.20～1.20 rad/s。只保留 FL+RR 与 FR+RL 的对角摆动，纯纵向运动保持四轮滚动。单次摆动时长在 0.18～0.32 s 采样，对齐 50 Hz 网格。同一对角组相邻两次实际离地的周期中位数为 0.60 s，P10/P90 为 0.52/0.76 s，中位频率为 1.67 Hz。

| 项目 | 500 条先导 | 100,000 条正式数据 |
| --- | ---: | ---: |
| 帧数 | 34,987 | 7,102,751 |
| 运动学接受条数 | 466 | 93,265 |
| 有效力矩帧 | 92.61% | 92.61% |
| 任一关节超限大于 0.01 Nm 的帧比例 | 0.30% | 0.20% |
| 生成耗时 | 5.51 s | 751.62 s |
| 磁盘体积 | | 6.3 GiB |

正式数据包含 1k 静止、24k 滚动、20k 侧移、15k 旋转、25k 耦合、6k 加速、5k 减速、4k 转换。具有有效力矩的单轴样本覆盖全部 150 个 vx、100 个 vy、240 个 wz 非零网格点。具有有效帧且名义指令非零的轨迹中，29.55% 落在全三轴低速区域内。各轴速度覆盖可见 `velocity_coverage.png`。拒绝轨迹中 6,687 条触发 IK 或关节连续性检查，196 条触发关节或轮速检查，部分轨迹同时触发两项。

数据位于 `data/go2w_apt_motion_v2_100k/`，包含 782 个 NPZ shard，逐 shard JSON 索引及 `complete.json`。力矩、状态、接触力和诊断按帧存储，`offsets` 保留轨迹边界。标注使用 MuJoCo 3.11.0、OSQP 1.1.3 和 19.126408 kg 的当前 MJCF。manifest 保存模型、配置、代码版本与各轨迹诊断。数据验证级别为 `offline_inverse_dynamics`，`physics_validated` 为 `false`。

单数值线程的 1、2、4、8 worker 短测端到端吞吐分别约为 1,888、2,830、4,382、5,208 帧/s。正式生成的轨迹时长和样本分布与短测不同，生成平均约 9,450 帧/s。正式任务各 worker 累计运动学生成 4,096.5 s、标注 1,517.3 s，分片写入 8.0 s。worker 累计时间与墙钟时间采用不同口径。

## TVAE 与 Torque Decoder

三帧窗口的末帧对齐 16 维力矩标签。状态为 58 维，包含世界速度转入机体系后的线速度和角速度、投影重力、机身高度、腿关节角及角速度、轮速、机体系轮心位置、接触状态和承载权重。使用命令组合哈希按轨迹划分训练与验证集。将分片解包为连续的帧张量，批次按索引取连续三帧。归一化参数来自训练集。

TVAE 的 Transformer 有 2 层、4 个头、128 维 token、256 维前馈层。后验经 16 维重参数采样，状态解码器重建三帧。训练使用连续变量 MSE、接触掩码 BCE 和前 20% 逐步升至 0.001 的 KL 权重。30 轮用时 499.94 s，最佳验证重建在第 30 轮，重建损失 0.000251，KL 2.6749，联合损失 0.002926。

冻结 Encoder 后，Torque Decoder 使用后验均值及后验样本训练四层 MLP `16 → 256 → 256 → 128 → 16`。有效力矩窗口数为训练 5,762,127 个、验证 630,581 个。30 轮用时 24.88 s，最佳模型在第 29 轮，腿部 MAE 0.1510 Nm、轮部 MAE 0.0655 Nm。验证每关节 RMSE 为腿部 0.235～0.401 Nm、轮部 0.101～0.110 Nm。bundle 保存标准化统计、模型身份、冻结 Decoder 和 Encoder。标准化 latent 约束为 ±3，Actor 的零输出对应静止轨迹的后验均值。

预训练曲线和预测散点来自 `runs/go2w_apt_motion_run/pretrain/` 的两个 JSONL 及验证样本文件。

## 控制、奖励和验证

Actor 使用 5×50 本体历史与三轴指令，输出 16 个 latent 和 16 个辅助动作。后者通过现有目标映射取得 12 个关节位置目标与 4 个轮速目标。反馈力矩与前馈力矩相加后，按电机能力统一限幅。写入 MuJoCo 前按电机对应的关节名称把每列转到原生电机顺序。

SuperMimic 的有效动作张量为 16 个力矩前馈 Nm、12 个相对名义姿态的目标偏置 rad、4 个轮速目标 rad/s。真实 Replay 和 imagination 使用同一转换，Decoder 冻结参数并保留对 latent 的输入梯度。SuperMimic 在 128/1024 环境做过接口与学习短测。正式后训练按后续指示采用原生 RSL-RL PPO。

真实与想象速度奖励均使用各轴独立的双尺度 Gaussian。粗尺度标准差为 `[0.20, 0.20, 0.30]`，占 0.3 权重。细尺度标准差按课程由 `[0.08, 0.08, 0.12]` 收紧到 `[0.02, 0.02, 0.04]`，占 0.7 权重。细尺度使用 10 步等效平均年龄的 EMA。平地采样涵盖每个轴的正负方向以及 0.01 起的非零小指令。严格零指令独立计算静止项。

评测采集每个用例的实际机身速度。每条记录包含全程和稳态偏差、MAE、RMSE、标准差、响应时间、超调、跌倒、越障与速度恢复时间。退出后按零速计入整体误差，另保存 `observed` 掩码记录确实执行过的步。越障成功由已有任务的单级台阶与楼梯通行判据计算。

早期评测发现 50 个平地用例全部跌倒。检查 MuJoCo 调用边界后，定位到写入电机的排列错误，修正后正式 PPO 从预训练 bundle 重新启动。修正后的零 Actor 动作站立检查在两条仿真环境保持 2.8 s，最终机身高约 0.402 m，力矩饱和率为零。修正后的 4096 环境短测在 27.98 s 完成 294,912 个 transition，PyTorch CUDA 峰值已分配内存 299 MiB。该短测 checkpoint 的 50 个平地用例无跌倒，仍几乎静止。单元测试覆盖实际和想象动作相等、电机排序、冻结梯度、正负轴采样、离线模型一致性与现有 PPO 入口。

## 正式运行与复现

在本工作区执行以下命令。正式数据和预训练复现请指定新的输出目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" ../.go2w-torque-cpu/bin/python -m tools.go2w_motion.bulk_generate \
  --backend mujoco --clips 100000 --seed 42 --workers 8 \
  --output-dir data/go2w_apt_motion_v2_reproduction

export PYTHONPATH=.:src:../UniLab/src
go2_python=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
"$go2_python" -m tools.train_go2w_apt_prior \
  --dataset data/go2w_apt_motion_v2_100k --output runs/go2w_apt_pretrain_reproduction
"$go2_python" -m tools.train_go2w_apt_ppo \
  --bundle runs/go2w_apt_motion_run/pretrain/motion_prior_bundle.pt \
  --output runs/go2w_apt_ppo_reproduction --envs 4096 \
  --seconds 3600 --flat-seconds 7200 --assessment-seconds 3600
```

本次 PPO 实际启动参数见 `runs/go2w_apt_motion_run/ppo_named_1h_command.json`，运行 PID 为 1331426。训练预算是在第 6 次更新、累计 65.64 s 的 checkpoint 基础上续到累计 3600 s。输出目录为 `runs/go2w_apt_motion_run/ppo_named/`，日志为同级 `ppo_named.log`，完整状态位于 `ppo_named/last.pt`。恢复时将相同 bundle、环境数和 PPO 参数传入，并使用 `--resume .../last.pt` 与大于 checkpoint 中累计训练时间的预算。checkpoint 恢复已通过最小验证。当前一小时预算内为全平地，长程实验的混合课程需至少 7200 s 且通过阶段评测，进入后为 40% 平地与 60% 混合地形。

短测和离线图存于 `runs/go2w_apt_motion_run/figures_smoke/`。正式结果出炉后可按下列命令生成同一组图。

```bash
../.go2w-torque-cpu/bin/python -m tools.plot_go2w_apt \
  --pilot runs/go2w_apt_motion_pilot/data \
  --dataset data/go2w_apt_motion_v2_100k \
  --pretrain runs/go2w_apt_motion_run/pretrain \
  --progress runs/go2w_apt_motion_run/ppo_named/progress.jsonl \
  --evaluation runs/go2w_apt_motion_run/ppo_named/final_evaluation.json \
  --output runs/go2w_apt_motion_run/figures_1h
```
