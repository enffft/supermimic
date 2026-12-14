# CoMotive M1 独立本体动力学补偿

## Controller 与执行接口

实验基于 `feat/sugarv2-m1-student` 的 `96bb7fd2eb0077aae4bde749d0141caf1f00c9c1`，使用 `go2_unilab`。起始工作区存在用户的未跟踪 `.vscode/`。Controller 为 `logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt`，原始示教、扰动示教和 B 表均可读取。训练使用 RTX 4070 SUPER 12 GB，回放和 PPO 采样计时使用 UniLab CPU MuJoCo。

前馈替换接口位于 `MotionBank.execute`。三种方式共用冻结的 PPO Actor、参考门控、C1 几何反馈、夹爪预压、动作合成、物理限幅和 50 Hz 仿真。可选的 `feedforward` 直接进入原 `map_control` 路径。默认从 B 表读取补偿，学习组传入网络预测，零前馈组传入 18D 全零。学习组的 B 表只用于评估诊断。表值通过新接口输入时，1024 环境的 motor23 与默认路径逐元素相同。

| 输入 | 维度 | 定义 |
| --- | ---: | --- |
| 投影重力 | 3 | 单位重力方向转至机身坐标 |
| 机身线速度和角速度 | 6 | 将世界系速度转至机身坐标，单位 m/s、rad/s |
| 腿位置和速度 | 24 | 12 个位置 PD 关节，按 FAR、FBL、RAR、RBL 顺序，单位 rad、rad/s |
| 轮速 | 4 | 四轮逻辑执行器顺序，单位 rad/s |
| 臂位置和速度 | 12 | Piper-X J1–J6，单位 rad、rad/s |
| 对称夹爪 | 2 | 两个滑动关节的位置和速度取均值，单位 m、m/s |

`DynamicsNetwork` 的唯一输入为上述 51D 本体张量。单帧及 4 帧模型采用 51/204 → 256 → 256 → 128 → 18，隐藏层 SiLU，输出层线性。4 帧窗口覆盖过去 60 ms，出生帧左侧填充当前值，换球保持历史连续。训练和运行使用同一关节映射。检查点保存归一化、物理尺度和输入输出顺序，加载后冻结参数。测试覆盖坐标系、世界系 yaw 旋转不变性、观测隔离、历史边界、限幅和保存恢复。

输出为腿 12D、臂 6D 的等效前馈力矩，单位 N·m。编译模型的腿部 Kp/Kd 为 250/9，臂部为 32/1。学习输出先裁剪到现有 B 表的 ±0.22 rad 等效偏移，随后按 `q_cmd = q_motion + τ_ff/Kp` 经过原有限幅。轮速和对称夹爪沿用 23D motor 接口。补偿中的参考速度项已经包含在监督标签内。

用于后续采集的 `DynamicsRuntime` 持有每个环境的本体历史。采样入口提供可选的前馈回调和真实 episode reset mask。回放存档包括状态转移、实际关节位置和速度、执行及扰动命令、触地与手指接触诊断、参考查询索引及前馈，关节加速度可在 episode 内从速度差分计算。实验运行了冻结 PPO 的采样计时，监督训练只更新独立 Dynamics Network。后续若更换补偿 network，PPO 更新需重新采集对应版本的 on-policy 数据。Action Decoder 如采用 BC，需要按新补偿从等效执行目标反求运动标签并投影。

## 监督标签与数据

训练标签为 `DynamicsTables.execution_labels` 的 `tau_total_pre`，并应用原执行有效位。B 表先求浮动基逆动力学，扣除接触力映射及被动力并纳入名义物体负载。对腿臂加入 `Kd · qdot_ref`，然后限幅等效偏移并取参考锚点投影前后的目标差乘 `Kp`，得到合成前的等效前馈。档案中的 `exec41` Torque 经过最终动作投影，实测执行器力矩包含反馈项，两者仅用于校验或诊断。

既有档案保存了当前和下一物理状态、事件、实际命令与 Teacher 标签。缺失的参考门控以真实物理转移和实际命令重放，篮筐支撑候选由记录的稳定落框事件推导，再经物理几何条件约束。逐帧调用原 `command_frame` 读表，并用冻结 Controller 对拍存档中的事件、motor23 和 exec41。通过对拍 **14,033,410** 帧，motor23 最大绝对差 **9.54e-7**，exec41 最大绝对差 **1.21e-4**（混合物理单位）。所有档案对应的前馈都来自 B 表。沿用原监督遮罩，屏蔽一条标准扰动失败轨迹末尾的 25 帧。完整保留原布局划分，使用真实物理本体状态，无需重新仿真采集或标注 QP。

| 档案 | 轨迹数 | 训练帧 | 验证帧 | 测试帧 |
| --- | ---: | ---: | ---: | ---: |
| 干净 | 1000 | 4,013,470 | 507,132 | 501,838 |
| 轻度扰动 | 900 | 4,005,256 | 507,141 | 0 |
| 标准扰动 | 900 | 3,998,019 | 500,529 | 0 |
| 合计 | 2800 | 12,016,745 | 1,514,802 | 501,838 |

B 表约 24% 的帧触发至少一个关节的偏移限幅标记，约 1.3% 的关节样本处于 ±220 mrad 附近。相邻帧约 6–7% 有至少一个关节变化超过 20 mrad。按特征统计超出干净训练分布 3σ 的比例，干净约 2.12%，标准扰动训练约 2.15%。扰动主要扩展短时状态邻域及尾部，整体时间分布仍以可恢复的参考跟踪为主。每关节的力矩、等效偏移、变化率和状态覆盖分位数可在数据摘要中查阅。[数据诊断](results/m1_learned_dynamics/data_analysis.json)

近邻分析在验证布局采样 3,500 个查询，从训练布局的 35,000 个样本中找最近邻。最近十分位的单帧归一化坐标 RMS 距离至多 0.0356，标签偏移 RMS 差 1.49 mrad，有 1/350 对出现某关节差超过 20 mrad。4 帧对应 0.0364、1.49 mrad、1/350。这说明当前 Controller 的物理执行分布中存在较强的可预测性，也存在局部歧义。任意目标加速度、接触切换和负载变化下的逆动力学仍需要额外信息。

## 监督训练结果

两个模型各训练 20 epochs，batch 4096，AdamW 学习率 3e-4，梯度裁剪 1.0，随机种子 731。每轮遍历 12,016,745 个训练样本，共 2,934 次更新。使用最多 50 万训练样本估计输入均值及标准差，输入尺度下限 0.01，输出按训练集等效位置标准差归一化，下限 0.005 rad。损失对 `(τ_pred − τ_B)/(Kp·s)` 使用 SmoothL1，腿、臂组分别取均值再等权平均。每 5 epochs 保存独立权重，两种模型均按混合验证损失选中第 19 epoch。峰值 CUDA tensor 分配约 4.42 GiB。单帧和历史模型的训练及离线验证分别用时 67.4 s 和 84.4 s。

| 模型 | 验证 SmoothL1 | 干净验证腿 / 臂 RMSE，mrad | 轻度验证 | 标准验证 | 干净测试 | 测试输出限幅率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单帧 | 0.001352 | 2.69 / 0.41 | 3.07 / 0.45 | 3.84 / 0.57 | 2.66 / 0.41 | 0.281% |
| 4 帧 | 0.000731 | 2.00 / 0.32 | 2.22 / 0.35 | 2.79 / 0.45 | 1.97 / 0.33 | 0.355% |
| 零输出 | — | — | — | — | 70.23 / 88.24 | — |

历史模型在干净测试集上将腿部等效位置 RMSE 降低约 26%，臂部降低约 21%。四条腿的髋关节误差为 0.36–0.41 mrad，外展与膝关节误差为 2.06–2.70 mrad。臂部 J2/J3 约 0.62/0.47 mrad，J5/J6 约 0.02 mrad。验证集上腿部误差集中在接近、转向和运输，臂部误差集中在抓取与抬升。两种模型在标准扰动验证集上的误差高于干净集。每关节 Torque MAE、RMSE、P95、等效位置误差及一阶差分分布均已保存。[单帧离线指标](results/m1_learned_dynamics/frame_offline.json) · [历史离线指标](results/m1_learned_dynamics/history_offline.json)

## MuJoCo 配对闭环

四组使用同一固定 20 场和随机 40 场，总计 150 颗球，确定性 Actor 从完整出生状态启动。每场使用原参考门控和抓后持球辅助协议，由真实双指接触和抬升触发辅助，由实际开爪和球体位置判定合法释放。落框统计为物理稳定事件数，完整成功还要求退场时所有目标球均在篮中并获得篮底支撑。

| 模式 | 首球双指接触 | 首球抬升 | 固定完成 | 随机完成 | 合法释放 | 稳定落框 | 持球 ≥2 s | 跌倒 / 掉球 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B 表 | 60/60 | 60/60 | 19/20 | 39/40 | 150 | 148 | 150 | 0 / 0 |
| 单帧 | 60/60 | 60/60 | 20/20 | 39/40 | 149 | 148 | 149 | 0 / 0 |
| 4 帧 | 60/60 | 60/60 | 20/20 | 38/40 | 150 | 149 | 150 | 0 / 0 |
| 零前馈 | 5/60 | 1/60 | 0/20 | 0/40 | 0 | 0 | 1 | 0 / 0 |

B 表复现了历史 58/60 完整成功。两种学习网络都恢复了固定集上的一场三球投放超时。随机集中，单帧的一次失败为三球投放超时。4 帧的一次失败为投放超时，另一次末球虽触发稳定落框，退场时整场未通过物理留篮核验。零前馈 55 场在抓取门控处超时，4 场在抬升处超时，另 1 场在篮筐朝向门控处超时。

以下为正常 60 场的逐场 RMS 中位数。跟踪误差按当前门控参考帧计算，含等待阶段。轮心误差使用本体系 FK，侧滑仅统计接地样本。各组按自身终止条件截断轨迹，零前馈的动作变化率覆盖的操作阶段较少。

| 模式 | Base XY / 高度，mm | Yaw / 倾斜，rad | 腿 / 臂跟踪，rad | TCP / 轮心，mm | 侧滑，mm/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| B 表 | 33.53 / 5.64 | 0.0490 / 0.0295 | 0.0409 / 0.0475 | 41.52 / 22.69 | 9.66 |
| 单帧 | 35.38 / 5.76 | 0.0505 / 0.0293 | 0.0418 / 0.0486 | 41.55 / 23.00 | 9.88 |
| 4 帧 | 32.53 / 5.72 | 0.0459 / 0.0294 | 0.0413 / 0.0472 | 41.55 / 22.74 | 9.58 |
| 零前馈 | 579.35 / 35.09 | 0.5880 / 0.0764 | 0.1268 / 0.1185 | 780.40 / 62.00 | 22.99 |

| 模式 | 腿臂命令变化，rad/s | 轮速命令变化，rad/s² | 腿臂实测加速度，rad/s² | 前馈变化，N·m/s | 前馈跳变帧比例 | 网络限幅比例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B 表 | 0.526 | 2.241 | 4.840 | 102.86 | 6.36% | — |
| 单帧 | 0.531 | 2.270 | 5.180 | 103.72 | 8.20% | 0.33% |
| 4 帧 | 0.531 | 2.250 | 5.009 | 103.61 | 7.18% | 0.33% |
| 零前馈 | 0.261 | 1.908 | 3.695 | 0 | 0% | — |

跳变定义为相邻控制步至少一个关节的等效偏移变化超过 20 mrad。网络限幅比例按关节统计。4 帧的底盘跟踪和侧滑略好，两个网络的实测关节加速度及前馈跳变均较 B 表增加。[逐场统计与关节误差](results/m1_learned_dynamics/closed_loop.json)

## 扰动恢复

从固定布局抽取 1–4 球各两场，分别施加轻度和标准扰动。使用上一轮示教的出生扰动和腿、轮、臂的时间相关动作扰动。前 3 秒使用较密注入节奏，之后使用较长间隔。各组在共同有效时段的初始物理状态、扰动开始时间、通道和裁剪前请求幅度均通过逐元素对拍。实际裁剪仍由各组命令及原执行边界决定。

恢复时间为扰动结束后，Base XY、Yaw、腿关节 RMS 和 TCP 误差同时回到各自阈值并保持 5 个控制步的用时。阈值取开始前 5 步平均误差的 1.5 倍与对应下限的较大值，下限为 0.05 m、0.08 rad、0.035 rad、0.05 m。统计同一批具有至少 5 步恢复窗口的共同扰动事件。该指标衡量局部跟踪误差，投放超时由完整任务指标记录。

| 模式 | 轻度完成 / 落框 | 标准完成 / 落框 | 轻度恢复事件 | 标准恢复事件 | 已恢复时间中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B 表 | 8/8 · 20 | 7/8 · 19 | 81/82 | 81/82 | 0.10 s |
| 单帧 | 8/8 · 20 | 7/8 · 18 | 81/82 | 81/82 | 0.10 s |
| 4 帧 | 6/8 · 17 | 8/8 · 20 | 81/82 | 80/82 | 0.10 s |
| 零前馈 | 0/8 · 0 | 0/8 · 0 | 72/82 | 73/82 | 0.10 s |

轻度和标准条件下，两模型和 B 表的首球均抬升 8/8，零前馈均为 0/8。四组均无跌倒或辅助掉球。标准扰动闭环中，单帧对同一控制时刻 B 表标签的腿/臂等效位置 RMSE 为 11.01/0.82 mrad，4 帧为 7.03/0.50 mrad。正常固定集分别为 8.98/0.56 和 5.55/0.36 mrad。闭环误差高于专家状态样本上的结果。历史模型轻度扰动下的两次失败均为投放超时。八场规模、成功数的交叉变化和 0.10 s 的恢复检测下限限制了对扰动鲁棒性排序的判断。[扰动逐场记录和全轨迹恢复统计](results/m1_learned_dynamics/closed_loop.json)

## 计算效率与测试

| 模式 | 单环境 CPU，ms | 1024 环境 GPU，ms | 1024 环境 PPO 采样，控制步/s | 相对 B 表 |
| --- | ---: | ---: | ---: | ---: |
| B 表 | — | — | 16,114 | — |
| 单帧 | 0.0447 | 0.0957 | 15,364 | −4.7% |
| 4 帧 | 0.0436 | 0.0901 | 15,171 | −5.9% |

纯推理计时包含本体归一化、网络、有限值检查和补偿限幅，输入已位于对应设备。采样计时复用了 PPO 采集入口，使用固定 Actor/Critic、Gaussian 采样、真实物理和现有奖励，网络与 Actor 一起在 CPU 执行。每组 1024 环境 × 64 步，三个计时批次取中位数。测试未运行优化器或动态入库。CPU/GPU 补偿最大绝对差为单帧 8.58e-6、4 帧 1.72e-5 N·m。三个前馈模式的 MuJoCo smoke test、实际回放和 14 项定向 pytest 测试通过。正式回放中 motor23 的 exec41 重建最大绝对差为 0。[计时原始统计](results/m1_learned_dynamics/benchmark.json)

## 建议与适用范围

本体输入能拟合这批 Controller 工况中的大部分前馈，尤其是机械臂及腿部髋关节。历史输入改善了离线精度，主要剩余误差集中在腿部外展、膝关节与接近、转向、运输阶段。学习模型在抓后辅助的固定和随机 MuJoCo 任务中均达到替代门槛。建议保留独立 Dynamics Network，下一阶段优先用单帧模型接入 Action Decoder。它在本轮正常任务完成 59/60，扰动完成 15/16，结构和采样开销也更小。保留 4 帧 checkpoint 作为精度对照。

结论的适用范围是当前参考、50 Hz 物理模型和抓后 CONNECT 协议。不同负载和参考产生的期望加速度有可能让相近的本体状态对应不同补偿。当前回放仍使用原参考、几何反馈和冻结 PPO 对差异进行闭环修正。未来无参考 Decoder 或真机状态估计下的性能需要独立验证。

## 产物与复现

实现提交为 `1a61b55ba1fd9db2676707a6f159e9a3774d8564`。模块位于 `src/supermimic/sugarv2/learned_dynamics*.py`，入口为 `scripts/m1_learned_dynamics.py`。实验目录为 `logs/m1_multiball/learned_dynamics.c0ZwdiEw/`。独立权重为 `fit/frame/best.pt` 和 `fit/history/best.pt`，两个最终权重为各自目录的 `epoch_20.pt`。标签分片和身份校验记录在 `labels/`，每组的 `results.json` 与物理轨迹位于相应的评估子目录。

同一参考 `e7eaee7d9066-31e0539b3332-1-00000000000163e1` 的视频和曲线保存在 `visuals/{table_b,learned,none}/`，其中 learned 使用 4 帧模型。每组包含 `actual.mp4`、`reference.mp4`、`trajectory.png` 和 `control.png`。实际和参考录像使用相同篮筐几何，参考录像保留同刻球位置供比较。B 表和 4 帧都完成该任务，零前馈在抓取等待处终止。标准扰动出生后 5 秒的录像和带扰动窗口标记的曲线在 `visuals/standard_{table_b,learned,none}/`。大文件位于本地实验目录，Git 包含报告和数值摘要。

从仓库根目录执行以下命令。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
controller=logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
clean=logs/m1_multiball/student_bc.VE5O70DU/demos
disturbed=logs/m1_multiball/student_disturbance.10nHtjvN
run=$(mktemp -d logs/m1_multiball/learned_dynamics.XXXXXXXX)
cli=(python scripts/m1_learned_dynamics.py)

"${cli[@]}" prepare --controller "$controller" --data "$clean" \
  "$disturbed"/{light_train,standard_train,light_validation,standard_validation} \
  --output "$run/labels" --batch 120
"${cli[@]}" fit --labels "$run/labels" --output "$run/fit" --epochs 20

fixed=()
random=()
random_root=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/eval_final.4Mudn8Jl
for count in 1 2 3 4; do
  fixed+=(--bank "logs/m1_multiball/eval_$count")
  random+=(--bank "$random_root/random_$count")
done
for variant in table_b frame history none; do
  source=(--mode "$variant")
  if [[ "$variant" == frame || "$variant" == history ]]; then
    source=(--mode learned --weights "$run/fit/$variant/best.pt")
  fi
  "${cli[@]}" evaluate --controller "$controller" "${source[@]}" "${fixed[@]}" \
    --save-traces --output "$run/${variant}_fixed"
  "${cli[@]}" evaluate --controller "$controller" "${source[@]}" "${random[@]}" \
    --save-traces --output "$run/${variant}_random"
  for level in light standard; do
    "${cli[@]}" evaluate --controller "$controller" "${source[@]}" "${fixed[@]}" \
      --disturbance "$level" --per-count 2 --seed 832 --save-traces \
      --output "$run/${variant}_$level"
  done
done
"${cli[@]}" benchmark --controller "$controller" "${fixed[@]}" \
  --weights "$run"/fit/{frame,history}/best.pt --cpus 1 3 5 7 9 11 13 15 17 19 \
  --output "$run/benchmark"
python -m pytest -q tests/test_m1_learned_dynamics.py tests/test_m1_dynamics_prior_ppo.py \
  tests/test_m1_student_bc.py tests/test_m1_dynamic_multiball.py
```

用已训练的 4 帧模型生成代表场景录像。将 `--mode learned --weights ...` 换成 `--mode table_b` 或 `--mode none` 可回放对应对照组。加上 `--disturbance standard --steps 250` 可复现标准扰动短程对照。

```bash
video=$(mktemp -d)/play
MUJOCO_GL=egl MPLBACKEND=Agg python scripts/m1_learned_dynamics.py evaluate \
  --controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt \
  --mode learned --weights logs/m1_multiball/learned_dynamics.c0ZwdiEw/fit/history/best.pt \
  --bank logs/m1_multiball/eval_1 --reference e7eaee7d9066-31e0539b3332-1-00000000000163e1 \
  --cpus 19 --video --output "$video"
ffplay "$video/actual.mp4"
```
