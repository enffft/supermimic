# M1 CVAE Student 多球采样审计与 120 分钟续训

2026-12-29。以两小时步态纠偏实验的 Final（第 30499 块）为基线，保持网络、790D Condition、64D latent、10 帧 History、冻结模块、损失、采样阈值和混合配额，额外续训 120 分钟。本轮 Best 仍是起点。无扰动 Final 完整完成 **3/20**、投放 **10/50**，起点为 **7/20**、**23/50**。90 分钟时恢复到 **7/20**，但投放只回到 **12/50**。 [上一轮第三次旋转定位](m1_cvae_student_post_release_rotation_audit.md) · [前序步态纠偏](m1_cvae_student_rotation_recovery.md)

## 固定验证结果

每种球数 5 场，固定 20 布局，每批 10 个并行环境。所有评测使用同一套参考、PD、辅助抓持和参考夹爪，运行 Student 策略时无 Teacher 接管。起点重跑复现上一轮正式评测。90 分钟结果保存于 39932。按当时的暂停指令安全保存到 40054，随后从该完整状态继续到 43153，本轮累计 **7200.10 秒**有效训练时间。评测和保存耗时单独计时。

| 无扰动指标 | 起点 30499 | +30 min 33507 | +60 min 36665 | +90 min 39932 | +120 min 43153 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 首球抓取 /20 | 19 | 14 | 12 | 20 | 18 |
| 首球投放 /20 | 18 | 7 | 7 | 10 | 10 |
| 第二球抓取 /15 | 4 | 1 | 0 | 2 | 0 |
| 第二球投放 /15 | 3 | 0 | 0 | 2 | 0 |
| 第三球投放 /10 | 2 | 0 | 0 | 0 | 0 |
| 第四球投放 /5 | 0 | 0 | 0 | 0 | 0 |
| 总投放 /50 | 23 | 7 | 7 | 12 | 10 |
| 完整任务 /20 | 7 | 4 | 3 | 7 | 3 |

| 正式评测 | 无扰动 完整／投放 | 轻度扰动 完整／投放 | 中度扰动 完整／投放 |
| --- | ---: | ---: | ---: |
| Teacher | 20／50 | 20／50 | 20／50 |
| Teacher 原始 Prior | 0／0 | 0／0 | 0／0 |
| 本轮 Best（起点 30499） | 7／23 | 9／26 | 7／24 |
| 本轮 Final（43153） | 3／10 | 4／11 | 2／7 |

阶段 Best 按无扰动与中度扰动的完整任务数、投放数、恢复表现和固定数据损失排序。起点与后续阶段采用相同批量打分。90 分钟的无扰动 7 场完整任务包括 730578、730665 两场双球成功。Final 的 3 场完整任务都是单球场景。Final 在 15 场多球任务中首投 7 场，其余 8 场在首投之前失败。多球严重跟踪终止从起点的 8 场增至 14 场。 [阶段统计](results/m1_cvae_student_multiball_continued_training/stage_evaluation.json) · [正式评测原始统计](results/m1_cvae_student_multiball_continued_training/final_evaluation.json)

![固定校验布局上的逐球投放与任务完成曲线](results/m1_cvae_student_multiball_continued_training/checkpoint_progress.png)

[+90 分钟策略完成 730578 双球的真实回放，参考与物理状态同步](results/m1_cvae_student_multiball_continued_training/minute90_730578_two_ball_success.mp4) · [回放物理记录](results/m1_cvae_student_multiball_continued_training/success_video_metrics.json)

## 多球采样覆盖

历史 120 分钟日志能精确恢复每球序的在线访问与普通在线加窗口的联合抽样，以及分支种子球序、方向、尝试和接受结果。历史日志独立保存了阶段与球序的边际计数，无法恢复两者的精确联合分布。起点 Replay 的 131,072 条是当时环形缓存库存。历史 Teacher 纠偏池保留了阶段与方向，池内 16,384 条缺少球序与布局索引。以下库存来自实际文件，历史流量只使用日志中存在的字段。 [历史数据与缺项](results/m1_cvae_student_multiball_continued_training/historical_coverage.json)

| 起点库存，样本数／布局数 | 正常专家 | 扰动专家 | Student 在线库存 | 可抽的专项窗口 | 真实 RSI 快照库存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第一球空爪旋转 | 3,224／121 | 2,980／61 | 8,057／55 | 3,675／32 | 779／118 |
| 第一球持球旋转 | 6,196／123 | 2,240／38 | 17,710／92 | 14,733／86 | 990／123 |
| 首球释放后撤离 | 2,517／123 | 9,702／107 | 6,083／59 | 0／0 | 520／123 |
| 第二球空爪旋转 | 4,581／91 | 3,034／50 | 5,639／41 | 4,053／32 | 914／91 |
| 第二球持球旋转 | 5,516／91 | 1,352／24 | 7,143／49 | 5,887／47 | 885／91 |
| 第三球空爪／持球旋转 | 2,805／59 · 3,447／59 | 2,414／33 · 1,048／19 | 2,910／23 · 2,366／23 | 1,993／17 · 1,721／15 | 559／59 · 551／59 |
| 第四球空爪／持球旋转 | 1,748／28 · 1,769／28 | 910／13 · 442／9 | 771／9 · 1,918／14 | 508／5 · 1,491／12 | 344／28 · 283／28 |

本轮统计记录 50,616 次真实优化批，配额始终为 **614／410／512／256／256**。训练采集得到 **103,661,568** 条有效物理转移，无效转移为 0。按训练执行实际阶段计数。旋转使用显式命令 `|ωz| ≥ 0.10 rad/s` 且平动速度小于 0.05 m/s。访问为 Student-only 控制步，事件为连续失配触发次数。专项标记包含回标与后续窗口。Teacher 数据量按分支起点归因，训练抽取按实际行归因，包含有放回的重复抽样。 [续训前段统计](results/m1_cvae_student_multiball_continued_training/coverage_0_to_stop.json) · [恢复后统计](results/m1_cvae_student_multiball_continued_training/coverage_resume_to_120.json)

| 阶段 | 真实访问 | 步态失配事件 | 新标记专项窗口行 | Teacher 接受／尝试 | 纠偏标签行 | 实际 RSI 启动 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第一球空爪旋转 | 5,809,263 | 25,475 | 2,512,847 | 146／236 | 9,198 | 3,986 |
| 第一球持球旋转 | 11,823,997 | 89,550 | 9,646,219 | 354／453 | 22,302 | 5,352 |
| 首球释放后撤离 | 5,269,280 | 0 | 0 | 依旋转事件启动 | 0 | 1,861 |
| 第二球空爪旋转 | 6,120,386 | 42,178 | 4,686,889 | 299／353 | 18,837 | 3,479 |
| 第二球持球旋转 | 5,497,595 | 39,513 | 4,295,463 | 148／205 | 9,324 | 3,755 |
| 第三球空爪旋转 | 2,350,634 | 15,965 | 1,735,719 | 110／139 | 6,930 | 1,721 |
| 第三球持球旋转 | 2,556,313 | 18,310 | 1,989,239 | 76／97 | 4,788 | 1,822 |
| 第四球空爪旋转 | 984,708 | 6,439 | 698,836 | 55／64 | 3,465 | 984 |
| 第四球持球旋转 | 1,038,394 | 7,312 | 781,188 | 26／37 | 1,638 | 783 |

| 阶段 | 实际平均每批行数，正常／扰动／普通在线／专项窗口／Teacher | 占 2048 行比例 |
| --- | ---: | ---: |
| 第一球空爪旋转 | 24.0／17.2／25.8／22.2／27.0 | 5.67% |
| 第一球持球旋转 | 46.0／13.0／59.4／88.2／66.5 | 13.33% |
| 首球释放后撤离 | 18.7／56.0／22.6／0／0 | 4.75% |
| 第二球空爪旋转 | 34.0／17.5／46.1／39.1／56.5 | 9.44% |
| 第二球持球旋转 | 41.0／7.8／29.3／38.9／28.2 | 7.09% |
| 第三球空爪旋转 | 20.8／13.9／17.2／14.7／21.3 | 4.30% |
| 第三球持球旋转 | 25.6／6.0／13.8／18.0／13.9 | 3.77% |
| 第四球空爪旋转 | 13.0／5.3／7.5／5.8／10.3 | 2.04% |
| 第四球持球旋转 | 13.1／2.6／5.6／7.1／5.0 | 1.63% |

第二球空爪转向真实访问覆盖 **96 个训练布局**。Teacher 接管尝试来自 93 个布局，接受分支来自 92 个布局。42,178 次事件中，38,309 次满足分支几何筛选，最终尝试 353 次，约占满足筛选的 **0.92%**，恢复率 **84.7%**。该阶段占全部专项窗口抽样的 **15.3%**，训练实际抽到 1,978,449 次。实际 RSI 启动按球序为 **44,899／28,692／14,496／7,081**。两段训练的布局覆盖各自保存，合计不累加重复布局。Teacher 分支按 `PLACE × yaw 方向` 排队，容量限制和按布局去重共同限制了通过几何筛选的候选转化为分支的比例。第二球正常通过检测、分支和批抽样，这组覆盖排除了“第二球被规则挡掉”。它仍允许更狭窄的物理状态分布出现覆盖差异。 [采集与分支代码](../src/supermimic/sugarv2/student_gait_recovery.py) · [在线抽样代码](../src/supermimic/sugarv2/student_dagger.py) · [RSI 代码](../src/supermimic/sugarv2/tracking_rsi.py)

早期 Teacher 池遗留的 1,347,323 次抽样无球序或布局索引，单列归入未知来源桶。新增 Teacher 纠偏标签共 **76,482** 条，全部带有球序、布局与参考帧来源。释放后撤离的状态由正常专家、扰动专家及普通 DAgger 覆盖。专项事件本身只围绕满足速度条件且参考为对角摆动的时刻。训练审计与样本采集均使用训练集，以下验证快照单独存放。

## 第三次旋转的同状态对照

从起点 Student 的真实闭环回放提取两帧，分别为显著旋转前 10 个参考帧和参考首次对角支撑后 6 帧。Teacher 和三个 Student checkpoint 复用相同的物理状态、History、Gate 和上一步动作，在各自分支按真实状态实时计算。恢复检查覆盖 qpos、qvel、控制和快照状态。六个快照恢复后首帧轮接触一致。现有接口未序列化 MuJoCo 原生 solver warmstart。交替采用前序诊断标准，每组至少维持 3 步，两有效支撑之间允许 45 步以内的接触过渡。表内每格为有效交替次数／Yaw 速度 RMSE（rad/s）。统计各自有效窗口，最多 300 步。 [起点同状态](results/m1_cvae_student_multiball_continued_training/paired_start.json) · [+90 分钟](results/m1_cvae_student_multiball_continued_training/paired_90.json) · [+120 分钟](results/m1_cvae_student_multiball_continued_training/paired_120.json)

| 布局与快照 | Teacher | 起点 | +90 min | +120 min |
| --- | ---: | ---: | ---: | ---: |
| 730481 转向前 | 10／0.021 | 0／0.249 | 0／0.248 | 0／0.251 |
| 730481 首摆 | 10／0.024 | 0／0.261 | 0／0.263 | 0／0.262 |
| 730578 转向前 | 6／0.018 | 0／0.208 | 7／0.066 | 0／0.201 |
| 730578 首摆 | 6／0.031 | 0／0.222 | 0／0.208 | 0／0.204 |
| 730744 转向前 | 7／0.030 | 7／0.064 | 7／0.075 | 0／0.221 |
| 730744 首摆 | 7／0.058 | 7／0.065 | 8／0.078 | 4／0.093 |

730481 首摆时实际航向差仅 **0.21°**，参考要求抬起同一对角组。以当前机身固定做 FK，起点 Student 对这两条腿的目标轮地净空为 **−40.8／−24.4 mm**，同状态 Teacher 为 **+28.9／+19.5 mm**。730578 首摆时亦出现两条参考摆腿的 Teacher 正净空与 Student 负净空。从这些精确快照以完整 Teacher 执行能恢复对角交替。本轮执行完整 Teacher，腿部单独干预的因果贡献仍需独立对照。

730744 的成功参考旋转是反向，两个失败案例为正向。三个首摆快照机身高度约 0.425–0.429 m。730481、730578、730744 的第二目标相对 Y 分别约 +1.43、+2.22、−2.25 m，History 里实际 yaw 速度方向也不同。旋转方向、目标几何与实际反馈共同变化，三个案例不足以分离这些因素。当前 History 只有 0.2 秒量级，首球切换至第三次显著旋转间隔约 2–3 秒，转向起点窗口中的信息来自当时已执行的物理反馈和上一动作。 [上一轮事件时序](m1_cvae_student_post_release_rotation_audit.md)

## 退化原因与架构核查

1. **验证专家误差下降，起点线上状态误差上升。** 使用同一批张量分别运行起点、90 分钟和 Final。正常专家固定验证集 13,612 行中，Final latent MSE 从 0.000846 降到 0.000738。起点冻结在线 Replay 的 131,072 条中，Final latent MSE 从 0.0983 升到 0.1091，腿目标 RMSE 从 0.0699 升到 0.0733 rad。该 Replay 的第二球空爪旋转 5,639 条中，腿目标 RMSE 从 **0.0891 升到 0.0961 rad**。在 Final 自己的末端 Replay 上，Final 对同一批行的全阶段 latent MSE 为 0.0817，起点权重为 0.0941。第二球空爪腿误差也从 0.0727 降至 0.0685 rad。这个交叉结果支持策略适配当前访问分布时，先前的偏离状态能力发生退化。Replay 行有时间相关性，而且来源为训练缓存，固定验证集的角色由另外的任务评测承担。 [固定状态动作及梯度探针](results/m1_cvae_student_multiball_continued_training/fixed_state_errors.json)
2. **短窗局部动作误差无法预测闭环稳定性。** 730481 转向前，同状态首帧腿目标 RMSE 从起点的 0.088 rad 降到 90 分钟的 0.028 rad，完整评测窗口仍为零交替。730744 同一转向前快照在起点权重能交替 7 次，Final 变成 0 次。730578 的 90 分钟成功也依赖接管时机。从早期已偏离快照出发时，该策略仍为零交替。结果直接说明持续换腿和闭环恢复需要独立于单步误差衡量。 [同状态轨迹统计](results/m1_cvae_student_multiball_continued_training/paired_120.json)
3. **权重变化局限在 Prior，因果根因尚待分离。** 核验一致的动作 Decoder、归一化和 Teacher/部署执行合同，逐张量比较起点、90 分钟和 Final 显示运动 Decoder 与夹爪参数一致，Prior 参数变化。Student 的确定性 64D latent 来自 Conditional Prior 的均值。Teacher posterior 另外读取未来参考。部署 Condition 包含真实 History、4D Task 和 6D 显式 Command，球序和对角状态未作为独立输入。同一架构在起点与 90 分钟均有多球完成案例，且同一物理快照的 Teacher 可以恢复。表征容量、输入可辨识性及优化取舍对不同状态的贡献尚待受控对照。 [Student 与动作目标](../src/supermimic/sugarv2/student_dagger.py) · [CVAE Condition](../src/supermimic/sugarv2/command_latent_cvae.py)
4. **目标的梯度尺度值得单独复核。** 在起点和 Final Replay 各固定抽 2,048 条可恢复 Student 样本，在三个 checkpoint 上离线测得 `0.1 × Latent MSE` 的 Prior 梯度范数约为 Action Loss 的 **2.6–5.2 倍**。两梯度余弦为 **0.49–0.63**。该探针表明这两组样本上的幅度不平衡和正向梯度夹角。正式混合 batch 的梯度占比与调权后的闭环收益均待独立验证。 [梯度原始记录](results/m1_cvae_student_multiball_continued_training/fixed_state_errors.json)

**下一步。** 保留 30499 为比较基线。先把起点可恢复偏离状态保留为固定锚点，用相同初始 checkpoint、采样量和评测合同对照是否能减少起点访问分布上的退化。保留 730481、730578、730744 的只读验证快照，以与完整多球结果共同检验持续换腿。若仍失配，再对第三次旋转的相似 Condition 与 Teacher 的摆腿目标做局部分析，分别检验历史信息与目标权重。当前结果支持受控消融和闭环验证，继续增加训练时长的收益尚无证据。

## Checkpoint 和复现

实验根目录为 `logs/m1_multiball/cvae_student_gait_recovery_continued_20261229_162340`。下列路径相对该目录。所有权重和原始长轨迹留在实验机。

| 阶段 | 策略与完整状态 |
| --- | --- |
| 起点、Best | `train/checkpoint_00030499/{student,state}.pt`，恢复段导出为 `restart_20261229_180336/train/best.pt` |
| +30 分钟 | `train/checkpoint_00033507/{student,state}.pt` |
| +60 分钟 | `train/checkpoint_00036665/{student,state}.pt` |
| +90 分钟 | `train/checkpoint_00039932/{student,state}.pt` |
| 安全停止、恢复点 | `train/checkpoint_00040054/{student,state}.pt` |
| +120 分钟、Final | `restart_20261229_180336/train/checkpoint_00043153/{student,state}.pt`，导出为 `restart_20261229_180336/train/final.pt` |

以下命令从实验主机仓库根目录执行。新目录用于复跑；首段按本轮实际停止点的累计秒数设置。真实运行在 +90 后收到停止请求，实际保存晚约 70 秒。预算使用原始第 30499 块的累计时间作为统一起点。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
ref="$base/cvae_teacher_transfer_20261228_104101"
pool="$base/cvae_student_adaptive_20261228_162612"
origin="$base/cvae_student_gait_recovery_20261229_000000/train/checkpoint_00030499/state.pt"
run="$base/cvae_student_multiball_continued_repro"
assets=(--controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt"
  --clean "$ref/catalog" --teacher "$ref/rl/best/teacher.pt")
opts=("${assets[@]}" --envs 1024 --per-count 32 --dev-per-count 5
  --pool "$pool/normal" --adaptive-normal "$pool/normal/alignment" --adaptive-disturbed "$pool/disturbed"
  --batch 2048 --lr 0.0001 --collect-steps 8 --updates 4 --replay-capacity 131072
  --recent-fraction 0.5 --teacher-probability 0.2 --teacher-decay-steps 25000000
  --no-online-pool --gait-recovery --gait-coverage --eval-env-batch 10
  --eval-every-minutes 30 --checkpoint-every-minutes 30 --interval-from-resume)
budget() {
  "$py" -c 'import sys,torch
s=torch.load(sys.argv[1],map_location="meta",mmap=True,weights_only=True)
print((s["elapsed_s"]+float(sys.argv[2]))/60)' "$origin" "$1"
}
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$origin" \
  --max-minutes "$(budget 5470.2898)" --output "$run/train"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$run/train/latest" \
  --max-minutes "$(budget 7200)" --output "$run/restart/train"
"$py" -u scripts/m1_student_dagger.py assess "${assets[@]}" --batch 10 --videos \
  --student "continued_best=$run/restart/train/best.pt" --student "continued_final=$run/restart/train/final.pt" \
  --output "$run/evaluation"

# 使用三个布局的真实起点策略快照测同状态转向。
old_policy="$(dirname "$(dirname "$origin")")/final.pt"
"$py" -u scripts/compare_m1_post_release_recovery.py "${assets[@]}" --student "$old_policy" \
  --output "$run/post_release"
"$py" -u scripts/compare_m1_post_release_recovery.py "${assets[@]}" --student "$run/restart/train/final.pt" \
  --snapshots-from "$run/post_release" --output "$run/post_release_120"

# 汇总库存、在线访问、Teacher 分支和真实 batch 组成。
for segment in "$run" "$run/restart"; do
  "$py" scripts/audit_m1_student_multiball_sampling.py \
    --source "$(dirname "$(dirname "$origin")")" --continued "$segment/train" \
    --pool "$pool" --output "$segment/audit"
done
"$py" scripts/audit_m1_student_fixed_state_errors.py --controller "${assets[1]}" --clean "$ref/catalog" \
  --expert-validation "$pool/normal/alignment" --policy "start=$old_policy" \
  --policy "final=$run/restart/train/final.pt" --replay "initial_online=$origin" \
  --replay "final_online=$run/restart/train/latest/state.pt" --output "$run/fixed_state_probe"
~~~

本轮训练、正式评测与只读诊断已完成。定期评测合同、来源统计和对角交替计数已核验，34 项既有测试通过。
