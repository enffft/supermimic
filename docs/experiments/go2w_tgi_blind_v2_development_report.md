# Go2W TGI Blind V2 开发报告

## 版本与已有证据

| 项目 | 记录 |
|---|---|
| 基础分支与提交 | `experiment/go2w-tgi-blind-v1`，`38d65242670e5b2b2f6178ca66fd1570dc8444b0` |
| 当前分支与 worktree | `experiment/go2w-tgi-blind`，`/home/yifeiy/ws_go2_unilab/supermimic-go2w-tgi-blind` |
| V2 源码状态 | 本地工作区变更。定时任务另外记录基础提交、源码清单和 SHA-256 |
| 参考实现 | `uwvwko-zzz/go2w-supermimic`，`9d15569a8e7d688eda27b3ed2ae14315ea90bbd2` |

V1 首次失败的执行器列错位已有实测证据，`a587522` 修复后的四小时重训通过 105/183（best）和 99/183（latest）。Latest 在 ±0.20 m/s 侧移命令下只达到 +0.011 / −0.008 m/s。正反偏航响应方向正确但幅值不足，单级上台阶最高实测通过 4 cm，20 cm 全部失败。这里沿用已有的实际评测结果。 [故障调查](go2w_tgi_blind_v1_failure_investigation.md) · [四小时重训报告](go2w_tgi_blind_v1_four_hour_retrain_results.md) · [结果](../validation/go2w_tgi_blind_v1_retrain/results.json) · [配置](../validation/go2w_tgi_blind_v1_retrain/resolved_config.yaml)

V1 的 H8 训练窗口线速度 RMSE 为 0.0276 m/s，角速度为 0.1405 rad/s。这两个聚合误差无法检验动作方向改变后的侧向响应。末期 Replay 中严重碰撞为 1,366/524,288 条（约 0.26%），却占 episode 结束事件约 75.9%。第 9,200 和 9,400 轮日志各捕获 2 和 1 个正例，均未召回。最后一个无正例的批次无法评估召回。V1 大腿映射与 OU 理论幅值可以从源码计算。大幅探索扰动是否造成力矩饱和、碰撞和侧移失败，仍需要 A/B 数据确认。 [V1 训练证据](go2w_tgi_blind_v1_four_hour_retrain_results.md)

参考项目的 V7 腿部目标偏移为 hip 0.25、thigh 0.60、calf 0.80 rad，轮速尺度 35 rad/s。OU 用 `rho=0.95` 的单位稳态标准差过程，再乘 0.15。其 V7 在已有版本上加入约 10 N 的非轮碰撞终止，扫描控制周期内物理子步，并将碰撞事件加入罕见事件采样。V6 的轮边抬升 shaping 属于独立实验。本站保留既有抬升奖励、10 N 轻触 / 60 N 严重碰撞标签，以及真实 reset 前终点，并独立归档严重事件。 [V7 flat.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/env/flat.py) · [terrain.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/env/terrain.py) · [train.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core/train.py) · [replay.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core/replay.py) · [rolling_rewards.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core/rolling_rewards.py) · [terrain_world_model.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core/terrain_world_model.py) · [collision.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core/collision.py)

## 动作协议及探索

V1 以默认姿态 `q0` 为原点。正向归一化动作乘 `upper−q0`，负向乘 `q0−lower`。V2 对同类关节统一使用对称偏移 `clamp(q0 + scale * a, lower, upper)`。预期执行顺序为 Actor 输出、OU 扰动、归一化裁剪、腿位置与轮速目标、每个物理子步的饱和 PD、按名称路由到实际执行器、记录真实执行动作。真实 PD、想象力矩及已启用的物理腿目标变化率使用同一映射。轮速默认 15 rad/s，同时可配 35 rad/s。逻辑顺序仍为 FL / FR / RL / RR，各腿 hip / thigh / calf，再接四个轮。 [控制协议](../../src/unisupermimic/tasks/velocity/go2w/contract.py) · [实际控制](../../src/unisupermimic/tasks/velocity/go2w/manager_terms.py) · [力矩与动作变化率](../../src/unisupermimic/tasks/velocity/go2w/reward_core.py)

| 关节 | V1 正向 / 负向目标幅值 | V1 方向内局部幅值 × 0.15 | V2 ±1 名义幅值 | V2 裁剪前 OU 标准差 |
|---|---:|---:|---:|---:|
| 左 hip | 0.895 / 1.095 rad | 0.134 / 0.164 rad | 0.25 rad | 0.0375 rad |
| 右 hip | 1.095 / 0.895 rad | 0.164 / 0.134 rad | 0.25 rad | 0.0375 rad |
| 前 thigh | 2.564 / 2.244 rad | 0.385 / 0.337 rad | 0.60 rad | 0.0900 rad |
| 后 thigh | 3.411 / 1.397 rad | 0.512 / 0.210 rad | 0.60 rad | 0.0900 rad |
| calf | 0.615 / 1.176 rad | 0.092 / 0.176 rad | 0.80 rad | 0.1200 rad |
| wheel | 15 / 15 rad/s | 2.25 / 2.25 rad/s | 15 rad/s（候选 35）| 2.25 rad/s（35 档为 5.25）|

数值由 `leg_limit_fraction=0.95`、默认站姿和动作公式计算。V1 两个方向的尺度不同，跨过零点的 OU 扰动没有单一线性标准差。V2 calf 正向在默认站姿处实际只能增加约 0.615 rad。动作裁剪、关节限位以及 OU reset 都会改变实测 RMS。默认探索项是 `1.0 × 0.15 × 1.0 × OU state`，分别对应 `algo.action_noise`、关节噪声、schedule multiplier 与单位稳态 OU 状态。低噪声对照只把各关节的 0.15 改为 0.10。可选衰减在 5,000 轮内从 1.0 线性降到 0.5，默认关闭。固定评测和播放关闭探索。

日志区分策略输出 RMS、归一化注入噪声、裁剪去除的幅值和比例、执行后相对策略的目标 RMS、关节末端限位比例，以及按关节的最后子步实测力矩饱和比例。每个域及有符号纯技能记录有效接触步、严重碰撞数和比例，耦合命令单列。奖励分组包括平地直行、低速侧移、高速侧移、偏航、站立和近台阶抬升，并记录每步加权项和无量纲 Rolling Gate。奖励参数维持 V1。 [训练日志实现](../../src/unisupermimic/tasks/velocity/go2w/tgi_logging.py)

## 严重碰撞归档与监督

真实采集保留控制周期最后子步的四轮接触力，以及所有子步内的非轮峰值力。严重归档要求真实 `term`、有效接触标签以及 `nonwheel_collision[...,1]` 同时成立。按时间索引采集截至碰撞的 H8 连续窗口，最后一个有效位置保留 pre-reset 动力学终点、归一化执行动作和真实接触标签。早期终止沿右侧补齐张量并关闭 mask。归档检查步号连续性、reset 边界和目标标识。Actor 继续使用近期有效起点与原有 5% 历史成功起点，独立严重池只为 WM 提供数据。

| WM 来源 | V1 / 动作空间对照 | V2 Full | V2 低事件对照 |
|---|---:|---:|---:|
| 普通真实窗口 | 50% | 50% | 55% |
| 困难接触与支撑切换 | 25% | 20% | 20% |
| 历史成功 | 12.5% | 12.5% | 12.5% |
| 其他历史罕见接触 | 12.5% | 7.5% | 7.5% |
| 严重碰撞窗口 | 0% | 10% | 5% |

空池回退到普通真实窗口。窗口数按 batch 取整，512 条 batch 在五池都有数据时实际采 `[257,102,64,38,51]`。如果每个严重窗口只有一步为正例且长度均为 8，该池贡献的正标签约为全批有效步的 1.25 个百分点。每次实际记录的碰撞监督批次另有正例数、有效步数以及严重正标签比例。峰力、跌倒、episode 步号与地形、等级、命令均写入归档。池按上下文、时长和峰力分桶，可用 2,048 个 CPU 窗口，约十余 MiB 量级。具体撞击部位未写入 Replay。归档批次有采集上限，集中发生的碰撞会抽样，以控制 CPU 拷贝和显存临时分配。 [Replay](../../src/unisupermimic/rl/algos/supermimic/replay.py) · [历史归档](../../src/unisupermimic/rl/algos/supermimic/history.py)

辅助头继续使用原有轮接触 BCE 和轮力 SmoothL1，严重碰撞 BCE 独立提供 `severe_pos_weight`，默认为 1，候选 5 或 10。有效接触与时间 mask 都会作用于 loss。无正例时召回写为 JSON `null`。现有碰撞概率仍用于想象 reward 和带梯度截断的 survival。独立 CPU 验证入口使用两套互斥种子采集正常策略分布及事件补充窗口并按 H1/H8/H16/H32 输出 Precision、Recall、F1、PR-AUC（平均精度口径）、FPR、Brier、概率分位数、校准分桶与有效正负例数。正常分布队列为固定 Actor 无探索、配置地形配额、等级 0–2 的独立样本，和正在变化的训练 Replay 分布会有差别。可指定训练正例率报告先验修正的敏感性，推理阈值仍沿用原实现。 [碰撞监督](../../src/unisupermimic/tasks/velocity/go2w/tgi_logging.py) · [独立验证](../../tools/validate_go2w_tgi_collision.py)

## 动作响应诊断和 checkpoint

诊断采集原生 CPU MuJoCo 的 `mjSTATE_INTEGRATION`，把全量 qpos、qvel、轮角、积分相关状态以及控制器所需历史、地形、命令、上一动作保存在统一起点。正负分支使用同一快照和 PD。模式 `fixed` 使用各自第一控制周期的 ± 扰动，随后执行同一标称序列。模式 `actor` 使用各分支自身的闭环历史，分别报告真实回报差分、WM 回报差分、Critic bootstrap 和局部 autograd。后者还提供固定 survival 权重的差分以对齐现有梯度截断。可选逐奖励项局部梯度。

默认扰动 0.01 / 0.03 / 0.05，剔除裁剪改变扰动方向的配对，其余按实际两分支动作间隔求中心差分。H1/H8/H16/H32 对应约 20/160/320/640 ms。记录 vx / vy / yaw 响应误差与符号、响应余弦、幅值比、动作到轮心/竖直/横滚误差和状态预测 RMSE，按技能、地形、动作方向及接触切换分组。接近零的响应单独计数。某个 Actor 到不了目标接触场景时记录缺失起点。输出逐例及分组 CSV、JSON、`response_direction.png`、`response_magnitude.png` 和 `horizon_comparison.png`。该工具的物理基准使用原生后端，尚需单独量化它与训练所用 Warp 的接触差异。 [配对工具](../../tools/diagnose_go2w_tgi_action_response.py) · [物理快照及闭环](../../src/unisupermimic/tasks/velocity/go2w/tgi_diagnostics.py)

V1 的命名执行器协议恢复原 full-range。V2 采用 `go2w_tgi_blind_v2_per_joint_actions`，记录逻辑顺序、执行器目标顺序、关节限位、偏移、轮速、PD 与传感器标签协议。完整 `last.pt` 还记录 Replay 配置、归档和网络归一化。新 checkpoint 内嵌 environment override，旧 V1 支持同目录 `env_overrides.json`。评测、播放、诊断均严格比较恢复后 task contract。V1 `best.pt`、`latest_actor.pt` 支持 Actor-only 评测和播放，WM 与 Critic 诊断使用 `last.pt`。A/B/C 都从零开始。

## 配置与后续命令

三个配置均保留 SuperMimic、Actor 253D、WM 特权地形 281D、Actor/WM/Critic 隐藏层 `[256,128,64]` / `[512,512,512]` / `[256,128,64]`、历史 5、H8、WM window 8、WM/Actor batch 512/256。平地、粗糙、上坡、下坡、单级上/下、连续上/下的配额依次为 20/10/5/5/15/10/25/10%，台阶档位为 2/4/8/12/16/20 cm。保留独立速度及地形课程、20% 目标速度覆盖、当前 Critic 和奖励。Motion Prior 关闭。 [A](../../src/unisupermimic/conf/supermimic/task/go2w_velocity/go2w_tgi_blind_v1.yaml) · [B](../../src/unisupermimic/conf/supermimic/task/go2w_velocity/go2w_tgi_blind_v2_actions.yaml) · [C](../../src/unisupermimic/conf/supermimic/task/go2w_velocity/go2w_tgi_blind_v2.yaml)

以下物理验证、诊断及对照命令留作后续，等主机训练空档后执行。

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-tgi-blind
source /home/yifeiy/miniconda3/etc/profile.d/conda.sh
conda activate /home/yifeiy/miniconda3/envs/go2_unilab
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Stage 1，两后端同初态、站立、单关节和单轮响应、16列命名路由
python -m tools.validate_go2w_tgi_physics --profile go2w_tgi_blind_v2 \
  --output logs/tgi_blind_v2/validation/physics.json

# Stage 2，V1 的原控制协议配对响应及奖励梯度
v1=logs/tgi_blind_v1/Dec11_named_actuators_4h
CUDA_VISIBLE_DEVICES="" python -m tools.diagnose_go2w_tgi_action_response \
  --checkpoint "$v1/last.pt" --output logs/tgi_blind_v2/diagnostics/v1_action_response \
  --mode both --eps .01 .03 .05 --horizons 1 8 16 32 --reward-gradients

# Stage 3，128环境完整链路
python -m tools.validate_go2w_tgi_gpu smoke --profile go2w_tgi_blind_v2 \
  --envs 128 --horizon 8 --output logs/tgi_blind_v2/validation/smoke-h8

# Stage 4，A/B/C 从零依次运行，切勿并发
common=(algo.seed=2026 algo.num_envs=2048 algo.horizon=8 algo.wm_window=8
        algo.wm_batch=512 algo.pi_batch=256)
for entry in A:go2w_tgi_blind_v1 B:go2w_tgi_blind_v2_actions C:go2w_tgi_blind_v2; do
  label="${entry%:*}"
  profile="${entry#*:}"
  python -u -m tools.train_go2w_tgi_blind_v1 --profile "$profile" \
    --output "logs/tgi_blind_v2/ab_equal_time/$label" --seconds 1800 --eval-every 1800 \
    "${common[@]}" || break
done

# 额外从零对齐真实转移数。预算包含 warmup，按完整训练轮次停止
for entry in A:go2w_tgi_blind_v1 B:go2w_tgi_blind_v2_actions C:go2w_tgi_blind_v2; do
  label="${entry%:*}"
  profile="${entry#*:}"
  python -u -m tools.train_go2w_tgi_blind_v1 --profile "$profile" \
    --output "logs/tgi_blind_v2/ab_equal_transitions/$label" --transitions 6000000 \
    --eval-every 99999 "${common[@]}" || break
done
```

60 分钟对照把 `--seconds 1800` 换为 `--seconds 3600`，并指定新的输出目录。按需单独追加以下候选之一，保持剩余条件一致。

| 变量 | Hydra override |
|---|---|
| 35 rad/s | `env.actions.mixed.control.wheel_velocity_scale=35.0` |
| 0.10 OU | `env.commands.velocity.grounding.hip_noise=0.10 env.commands.velocity.grounding.thigh_noise=0.10 env.commands.velocity.grounding.calf_noise=0.10 env.commands.velocity.grounding.wheel_noise=0.10` |
| 开启衰减 | `env.commands.velocity.grounding.noise_schedule.enabled=true` |
| 5% 严重碰撞窗口 | `'algo.contact_sampling=[0.55,0.20,0.125,0.075,0.05]'` |
| 严重正例加权 | `env.commands.velocity.grounding.severe_pos_weight=5.0` 或 `10.0` |

评测关注每轴速度、正反方向、碰撞与存活率、目标和实测腿轮幅值、H8 响应和低台阶通过率。完整固定评测使用三个种子的 183 个案例，`--compact` 则为训练中单种子的小评测。

```bash
run=logs/tgi_blind_v2/Dec11_1500_1h
CUDA_VISIBLE_DEVICES="" python -m tools.evaluate_go2w_tgi_blind_v1 \
  --checkpoint "$run/best.pt" --output "$run/eval_best_full.json"
CUDA_VISIBLE_DEVICES="" python -m tools.evaluate_go2w_tgi_blind_v1 \
  --checkpoint "$run/latest_actor.pt" --output "$run/eval_latest_full.json"
CUDA_VISIBLE_DEVICES="" python -m tools.play_go2w --checkpoint "$run/best.pt" \
  --terrain flat --vx 0 --vy .20 --wz 0 --seconds 10
CUDA_VISIBLE_DEVICES="" python -m tools.play_go2w --checkpoint "$run/best.pt" \
  --terrain multi_stairs_up --level 3 --vx .30 --seconds 35

CUDA_VISIBLE_DEVICES="" python -m tools.validate_go2w_tgi_collision \
  --checkpoint "$run/last.pt" --output "$run/collision_holdout" \
  --episodes 64 --steps 300 --min-events 10
```

## 检查与风险

- V1、V2 Actions、V2 Full 的 Hydra 配置和控制/Replay 参数均通过轻量 CPU 构造检查。
- V1/V2 单线程 CPU 回归共 27 项通过，耗时约 2.4 秒，1 项原生接触探针被排除。覆盖关节映射、限位和梯度、OU 状态与裁剪、短窗口和 reset、独立严重采样、Replay 恢复、加权 BCE、缺失召回、概率修正以及线性系统中心差分。使用小张量和现有几何测试，无 Go2W 物理 rollout。
- 改动的 Python 文件通过 Ruff，`git diff --check` 与启动脚本 `bash -n` 通过。
- 本轮未运行 GPU smoke、资源 benchmark、真实接触阈值探针、V1 checkpoint 物理对拍、独立碰撞 holdout 及 A/B/C 对照。待确认 2048 环境的 V2 资源占用与吞吐、V2 真实 PD/接触响应、侧移改善、重采样后概率的校准、罕见接触组在 H16/H32 的可信度与 20 cm 越障能力。默认 2048/H8 取自 V1 相同机器的实测基线。

## 一次性训练安排

用户确认跳过事前 GPU 和物理验证，于 **2026-12-11 15:00 北京时间（07:00 UTC）** 直接启动 C。已在主机 `atd` 注册任务 **19**，并用 `atq` 核对时间、用 `at -c` 核对指向的启动脚本。状态在注册后为 `SCHEDULED`。

| 项目 | 路径或值 |
|---|---|
| 启动脚本 | `logs/tgi_blind_v2/Dec11_1500_1h_control/launch.sh` |
| 训练输出 | `logs/tgi_blind_v2/Dec11_1500_1h/` |
| 环境 | `/home/yifeiy/miniconda3/envs/go2_unilab` |
| 正式参数 | V2 Full、2048 环境、H8、WM batch 512、Actor batch 256、seed 2026 |
| 预算 | 3,600 秒有效训练，整轮结束时停止，通常在 16:00 以后完成 |
| 定期评测 | 每 1,800 秒执行 compact Actor-only，保存 `best.pt`、`latest_actor.pt` 及完整 `last.pt` |

脚本在 15:00 启动窗口内验证源码、配置、独立输出目录和进程锁，检查 GPU compute PID、至少 9,500 MiB 空闲显存、4 GiB 可用内存、12 GiB 可用磁盘。发生冲突时一次性跳过，状态以及具体资源记录分别见 `status.tsv` 和 `launcher.log`。通过后才启动训练，并每 10 秒采样 GPU 显存、利用率、温度。训练日志包括 PID、完整命令、退出码、独立 stdout/stderr 和 traceback。有效预算由 learner 的采集与训练计时累积，初始化、warmup、定期评测与常规 checkpoint I/O 不计入；按整轮收尾并检查预算和三个 checkpoint。注册时现有 M1 训练仍在另一代码目录运行。本轮保持其进程、源文件及环境原状。没有提前启动 Go2W 训练，也没有读取旧模型到 GPU 或改动已有权重与日志。

```bash
job=logs/tgi_blind_v2/Dec11_1500_1h_control
atq
at -c 19 | rg '^exec /bin/bash'
cat "$job/status.tsv"
tail -F "$job/training.stdout.log" "$job/training.stderr.log"

# 在任务执行前取消该条一次性预约
atrm 19
```

## 文件清单

| 范围 | 文件 |
|---|---|
| 动作、环境、部署 | `contract.py`、`manager_terms.py`、`env.py`、`deployment.py`、`config.py` |
| 探索、接触、训练日志 | `tgi.py`、`tgi_contacts.py`、`tgi_logging.py` |
| 学习器和 Replay | `rl/algos/supermimic/learner.py`、`replay.py`、`history.py` |
| 新配置 | `go2w_tgi_blind_v2_actions.yaml`、`go2w_tgi_blind_v2.yaml` |
| 配对诊断 | `tgi_diagnostics.py`、`tools/diagnose_go2w_tgi_action_response.py`、`tools/validate_go2w_tgi_collision.py` |
| 训练、评测、可视化、后续验证 | `tools/train_go2w_tgi_blind_v1.py`、`tools/evaluate_go2w_tgi_blind_v1.py`、`tools/play_go2w.py`、`tools/validate_go2w_tgi_physics.py`、`tools/validate_go2w_tgi_gpu.py` |
| 回归 | `tests/tasks/test_go2w_tgi_blind_v2.py` |
| 主机任务 | `logs/tgi_blind_v2/Dec11_1500_1h_control/` 下的启动脚本、源码摘要、任务 ID 和状态记录 |
