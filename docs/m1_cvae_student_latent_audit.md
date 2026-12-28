# M1 CVAE Student 同状态 latent 与闭环接管审计

使用 CVAE Final Teacher 和混合训练 Best8467，沿用原固定 20 场、rolled Motion Bank、seed 731 和 50 Hz 物理控制。完整出生回放复现 Teacher 的 **20/20 完整任务、50/50 投放**，以及 Student 的 **4/20 完整任务、13/50 投放、第二球 0 次捕获**。本实验只执行推理与物理回放。

## 共享 Decoder 合同

全部 8 个参数张量及 10 个缓冲区逐张量一致。每步对同一实际 History、Task、Command 计算 Student Prior 和 Teacher Posterior 的确定性 `tanh(mu)`。将同一个 Posterior latent 分别送入两个 Decoder，腿、轮、臂物理目标的最大绝对差在两组出生回放和所有接管分支中均为 **0**，检查容差为 1e-7。自主 Jaw 与 reference jaw 独立计算。

固定专家数据沿用最近续训时独立保存的验证分片，核对了 Teacher、Controller、参考和分片哈希。用留档的 Posterior latent 对专家动作做批量复算，最大绝对差为 6.14e-6。复算采用 2,048 条批量，原数据由 20 条物理 lane 采集。同批输入下两个 Decoder 的输出仍完全一致。

[模型、控制及参考合同](results/m1_cvae_student_latent_audit/contract.json) · [同 latent 动作核验](results/m1_cvae_student_latent_audit/decoder_maxima.json) · [固定验证池核验](results/m1_cvae_student_latent_audit/fixed_expert_contract.json)

## 实际访问状态上的误差

每一条记录在同一真实状态上查询两个 Encoder，Teacher 额外读取该状态、Gate 和原参考时钟对应的未来帧。固定专家集每 8 步取样，另外对 Teacher 和 Student 各自完整出生回放的每个有效控制步做同状态配对。下表的动作误差由两种 latent 的实际 Decoder 输出直接计算。Jaw 单独比较自主与参考的单侧滑移目标。

| 状态来源 | 有效步 | Latent MSE | 每步 latent RMSE 中位数／P95 | 腿 RMSE（rad） | 轮速 RMSE（rad/s） | 臂 RMSE（rad） | Jaw RMSE（mm） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 固定专家验证集 | 12,601 | 0.000914 | 0.0248／0.0490 | 0.00543 | 0.0999 | 0.00289 | 0.102 |
| Teacher 逐步闭环 | 100,828 | 0.000916 | 0.0247／0.0496 | 0.00547 | 0.0995 | 0.00287 | 0.102 |
| Student 逐步闭环 | 37,126 | **0.09595** | **0.2426／0.5907** | **0.07136** | **0.7566** | **0.02361** | **0.622** |

Student 访问状态上的 Latent MSE 是固定专家验证集的约 **105 倍**。Teacher 与 Student 实际执行的底盘 XY／yaw／TCP 逐步汇总 RMSE 分别为 7.00 mm／0.184°／8.04 mm 和 53.21 mm／4.97°／83.96 mm。两个策略到达的阶段和帧数不同，逐步汇总描述各自实际访问分布。

| 阶段 | Student 有效步 | 固定专家 Latent MSE | Student Latent MSE | Student 腿／轮／臂 RMSE（SI） | Student Jaw RMSE（mm） | Student XY／yaw／TCP RMSE（mm／°／mm） |
|---|---:|---:|---:|---:|---:|---:|
| 接近及旋转 | 13,254 | 0.001176 | 0.08312 | 0.0638／0.671／0.0219 | 0.076 | 68.8／7.73／120.9 |
| 抓取及抬升 | 1,520 | 0.001189 | 0.06059 | 0.0387／0.909／0.0273 | 2.164 | 102.1／5.74／134.7 |
| 运输 | 6,313 | 0.000575 | 0.06195 | 0.0728／0.710／0.0198 | 0.185 | 44.2／2.52／58.1 |
| 对准及投放 | 13,773 | 0.000846 | 0.13390 | 0.0803／0.839／0.0209 | 0.120 | 27.9／1.58／31.5 |
| 第二球接近及旋转 | 4,010 | 0.001239 | **0.16578** | 0.0909／0.845／0.0301 | 0.050 | 120.7／13.88／215.7 |

阶段取自既有 RSI 阶段函数。第二球行是接近及旋转的子集，退离阶段仅进入全程统计。

八场严重跟踪终止回放中，距终止 **5–10 秒**、**3–5 秒**、**1–3 秒**、**最后 1 秒**的 Latent MSE 分别为 **0.1026、0.1827、0.1053、0.0362**。腿部目标 RMSE 同期为 0.0801、0.0984、0.0596、0.0205 rad，TCP 跟踪 RMSE 则从 49.7 mm 逐步增至 525.3 mm。latent 和动作误差在触发终止前数秒已显著增大，接近终止时 latent MSE 回落与物理误差恶化同时发生。该时间关系来自回放，接管实验进一步检验替换 latent 的实际作用。

在 Student 全部 37,126 步中，有 161 步的 latent MSE 低于或等于固定专家全局均值。其中 4 步的轮速目标误差高于专家逐步 P95，腿、臂及 Jaw 均为 0 步。例子是布局 740 第 5 步，latent MSE 为 0.000800，轮速目标 RMSE 为 0.239 rad/s，超过专家逐步 P95 的 0.180 rad/s。小 latent 误差可伴随局部轮速偏差，本批主要差距仍在实际访问分布上的整体预测误差。

![按阶段统计的同状态 latent、动作和 TCP 误差](results/m1_cvae_student_latent_audit/phase_errors.png)

[严重终止前误差曲线](results/m1_cvae_student_latent_audit/before_severe.png) · [分布统计](results/m1_cvae_student_latent_audit/distributions.json) · [终止前分窗数据](results/m1_cvae_student_latent_audit/before_severe.json) · [小 latent 误差样本](results/m1_cvae_student_latent_audit/low_latent_action_examples.json) · [逐步误差原始数据](results/m1_cvae_student_latent_audit/per_step_errors.npz)

## 同状态物理接管

从四个失败布局的 Best8467 实际回放中选取八个控制步。布局 588 覆盖首球投放后切换及持续转向偏离，352 覆盖第二球旋转开始及航向偏离，77 覆盖第二球接近及抓取前偏离，741 覆盖首球持球接近篮筐的两个时刻。77 的早起点已存在航向误差，仍早于同布局的后起点 2.8 秒。

A 自主 Student，B 将实时 Posterior latent 注入冻结 Student Decoder 且保留每步自主 Jaw，C 用实时 Posterior、Teacher Decoder 和 reference jaw。B 的 Jaw 继续读取本分支当前 Prior latent。三组共享既有严重跟踪终止阈值及其状态、PD、原时钟和抓取交互，并执行至原终止。接管组的统计以快照为实验单元，两个快照来自同一布局。

| 布局和接管点 | 回放 tick | 当前球 | 初始 XY／绝对 yaw／TCP（mm／°／mm） | A 新投放 | B 新投放 | C 新投放 |
|---|---:|---:|---:|---:|---:|---:|
| 741 持球接近 | 1367 | 1 | 18.0／4.87／52.9 | 0 | 2 | 2 |
| 741 持球偏离 | 1470 | 1 | 50.7／5.49／84.9 | 0 | 2 | 2 |
| 352 旋转开始 | 1885 | 2 | 13.0／0.25／14.1 | 0 | 2 | 2 |
| 352 航向偏离 | 1925 | 2 | 9.9／3.86／26.4 | 0 | 2 | 2 |
| 588 首球后切换 | 1896 | 2 | 13.3／0.07／13.7 | 0 | 1 | 1 |
| 588 旋转偏离 | 2076 | 2 | 53.8／2.09／58.6 | 0 | 1 | 1 |
| 77 第二球接近 | 2355 | 2 | 12.2／9.69／88.4 | 0 | 3 | 3 |
| 77 第二球抓取前偏离 | 2495 | 2 | 75.2／10.24／161.1 | 0 | 0 | 0 |

- **B 与 C 都恢复了 7/8 条分支的完整任务。** 八个起点里，第二球捕获、抬升、投放均为 A 的 0/8、B 的 7/8、C 的 7/8。只统计接管时目标已经是第二球的六个起点，结果为 0/6、5/6、5/6。B、C 都新增 13 次投放。A 六次严重跟踪终止，两次在 741 持球时掉球。B、C 均无掉球。
- **旋转和跟踪随替换改善。** 588 旋转偏离起点接管 1 秒后，A 的 XY／yaw／TCP 误差为 110.4 mm／6.69°／143.2 mm，B 为 36.1 mm／0.36°／33.1 mm，C 为 35.8 mm／0.37°／33.0 mm。前两秒内 85 个参考计划摆动的转向步，A 的对角支撑为 0%，B、C 为 68.2%。B 在 10.24 秒进入 45 mm、11.16 秒捕获、11.48 秒抬升、35.20 秒投放第二球。352 航向偏离起点的对角支撑从 A 的 2.5% 增至 B、C 的 67.5%。支撑统计使用 MuJoCo 轮地接触和大于 3 mm 的轮胎几何净空。
- **77 晚接管失败，较早接管成功。** 第 2495 步接管时，B、C 稍微改善短时 XY 和 TCP，至原抓取超时仍距球至少约 244 mm。第 2355 步接管时，B 以 4.6 mm 最小 TCP–球距离完成第二球和余下两球，C 取得相同任务结果。两次接管保留各自原时钟。这个对照表明恢复结果随介入时刻变化，尚未区分后期几何偏离和剩余参考推进时间的各自贡献。

恢复的 qpos、qvel、最后 Motor23、控制量、History、任务计数、Gate、参考时钟、CONNECT 激活与锚点逐张量一致。恢复后打包状态最大差 5.96e-8，指尖接触一致，轮地传感器 6/24 行不同。MuJoCo 原生积分时钟与求解器 warmstart 未恢复，原生时钟最大差 49.90 秒。A 的终止类型 8/8 与出生续跑相同，终止步数最多相差一步。A 恢复后前一秒的 qpos 最大差为 1.34e-5。首步 Motor23 最大差 2.98e-7。

[快照与接管时刻](results/m1_cvae_student_latent_audit/snapshots.json) · [逐分支状态、步态和事件](results/m1_cvae_student_latent_audit/takeovers_summary.json) · [恢复张量校验](results/m1_cvae_student_latent_audit/restore.json) · [A 与原回放续跑核验](results/m1_cvae_student_latent_audit/restore_continuation.json)

视频按同一个快照时刻对齐，先结束的列保持最后画面。时间曲线中的动作和 latent 差值始终比较各分支当前状态下的 Prior／Posterior，包含与该步实际执行动作对应的反事实输出。

- [588 旋转偏离并排视频](results/m1_cvae_student_latent_audit/episode_588_second_turn_drift_snapshot_5.mp4) · [误差曲线](results/m1_cvae_student_latent_audit/588_second_turn_drift.png)
- [77 较晚接管并排视频](results/m1_cvae_student_latent_audit/episode_77_second_pregrasp_drift_snapshot_7.mp4) · [较晚接管误差](results/m1_cvae_student_latent_audit/77_second_pregrasp_drift.png) · [较早接管误差](results/m1_cvae_student_latent_audit/77_second_approach.png)

## 结论与范围

**已验证。** 当前 Decoder 完全共享。固定专家验证集的低误差代表 Teacher 的正常运动分布。Best8467 的真实闭环状态，尤其第二球接近，进入了预测误差高得多的分布。七个快照只替换运动 latent 就恢复了多球任务，且全部七次均使用自主 Jaw 完成。这里的 Oracle 仍然依赖实时未来参考。

**仍待区分。** 自主 Jaw 在 Student 实际抓取及抬升状态的误差高于专家状态。B 与 C 的逐快照任务结果相同，因此这批接管无法给出 Jaw 作为独立主要瓶颈的证据。四个布局的预选快照也不足以估计整体恢复率。大幅 latent 偏差可能来自状态分布覆盖、部分可观测或既有监督优化的限制，这些机制尚未分离。77 晚接管中，完整 Teacher 也未重回捕获区，不能把该时点的失败全部归因于 Prior。

## 复现命令与产物

原始物理轨迹、逐步实际动作及 latent、完整快照保存在本地 `logs/m1_multiball/cvae_student_latent_audit_20261228_084712`。GitHub 保留精简逐步误差、逐场结果、恢复校验、图表和视频。35 项定向回归通过。

```bash
conda activate go2_unilab
audit=docs/results/m1_cvae_student_latent_audit
out="logs/m1_multiball/cvae_student_latent_audit_$(date +%Y%m%d_%H%M%S)"
bash "$audit/run.sh" "$out" 2>&1 | tee "$out.log"
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/summarize_m1_cvae_student_latent.py "$out" \
  --videos 588_second_turn_drift 77_second_pregrasp_drift
```

原运行在保存出生轨迹和快照后，首次接管因新 lane 的终止字段尚未初始化而退出。修复后从原快照使用 `bash "$audit/run.sh" "$out" --takeovers-only` 完成全部接管；完整命令在新目录会连续执行。

[实际参数](results/m1_cvae_student_latent_audit/run.sh) · [Teacher 逐场结果](results/m1_cvae_student_latent_audit/teacher_summary.json) · [Student 逐场结果](results/m1_cvae_student_latent_audit/student_summary.json) · [测试日志](results/m1_cvae_student_latent_audit/pytest.log)
