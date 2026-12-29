# M1 CVAE Student 动态物理 RSI 与固定历史 Anchor

从第 30499 块续训。该版本在固定 20 场验证任务完成 7 场、投放 23/50。之前的 120 分钟续训最终完成 3 场、投放 10/50。同一历史物理状态上的闭环对照显示，较新策略在角速度命令正常时失去了部分对角交替能力。同一训练状态分布的动作误差也随在线 Replay 覆盖而上升。 [前次续训](m1_cvae_student_multiball_continued_training.md) · [首投后旋转审计](m1_cvae_student_post_release_rotation_audit.md) · [恢复实验](m1_cvae_student_rotation_recovery.md) · [同状态诊断](m1_cvae_student_rotation_diagnosis.md)

## 训练数据流

原物理池将 Teacher 和在线快照放进同一个参考时间窗。Teacher 占满 3 个位置时，在线代码找不到可替换的槽。第 30499 块的在线物理池为空。原 Anchor 只能在普通在线采样分支使用。自适应训练的 `gait.mix()` 路径缺少 Anchor 输入，CLI 也拒绝这一组合。

DeepMimic 用参考状态覆盖运动中段，并用提前终止控制倒地后样本的占比。BeyondMimic 将参考序列按一秒分箱，对失败率做 EMA，向失败前分箱传播权重，并混入均匀采样。其消融中，三个长序列采用自适应采样时约 10k iterations 收敛，关闭后 30k 迭代仍未通过 MuJoCo sim-to-sim。官方实现将失败计数平滑后用前向读取的卷积为失败前窗口分配权重。本次将这些原则应用于真实 Student 物理状态。 [DeepMimic §6.1、§6.2、§8](https://arxiv.org/abs/1804.02717) · [BeyondMimic Adaptive Sampling 与消融](https://arxiv.org/abs/2508.08241) · [BeyondMimic 官方采样实现](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L207)

| 初始化来源 | 配置 | 容量与准入 |
| --- | ---: | --- |
| 完整任务起点 | 30% | 从参考第 0 帧初始化 |
| Teacher Reference RSI | 35% | 训练集 Teacher 成功轨迹，每个参考窗最多 3 个 |
| Student Visited RSI | 10% | 每球序每阶段 96 个，每参考窗每组最多 2 个 |
| Student Failure RSI | 25% | 每球序每阶段 64 个，每参考窗每组最多 3 个，Teacher 恢复通过后准入 |

Student 动态池按球序及阶段分配，最多存 3,072 个访问快照和 2,048 个困难快照。同组优先替换较早且当前无环境从其练习的快照。访问候选来自安全的参考窗或阶段变化，也优先捕捉实测对角交替、抓取、抬升、投放和目标切换。每个控制步至多加入 12 个访问候选。交错的短环形暂存给每个环境保留最近 3 次候选位置，间隔 10 步。基于既有腿部、摆腿、接触检测，加上 XY、Yaw、TCP 和物理终止信号，送审当前或提前 10–25 步的可用快照。提前候选按与触发点的距离衰减，Teacher 分支对每球序保留尝试机会。

Teacher 在独立物理分支恢复初始快照并重算首帧标签。旋转验收检查稳定对角组交替、角速度跟踪和物理有效性。抓取、投放等阶段按任务事件或持续跟踪下的参考进展验收。通过时，原始 Student 快照进入 Failure RSI，分支产生的 Teacher latent 与动作进入纠偏 Replay。失败尝试记录在 Teacher 分支日志。Student 每次从动态池恢复后，在当前球序最多 125 步内判定练习结果，任务切换时结算。采样按球序、阶段和池内权重抽取。池内难度以先验 0.25、平滑强度 4 估计，乘以参考时间窗权重，并混入 30% 均匀抽样。动态池少于 32 个时，本应分配给该池的环境从 Teacher Reference RSI 启动。

动态快照保存机器人和四个球的 qpos/qvel、任务 Gate 和球序、已投放标记、辅助抓持约束、上一动作与控制、Reward 状态、结束原因及 History。History 使用当前观测入栈前的十帧窗口。恢复后输入构造按原时序推入当前观测，每次动态启动都对比 Teacher 首帧 latent、动作与 Command。MuJoCo 原生 solver warmstart 仍未序列化，恢复后接触传感器与后续轨迹允许出现微小差异。

训练使用第 30499 块有效在线行中的原始 Teacher latent 和动作。Anchor 固定文件按 SHA-256 随训练状态引用，筛除不在训练目录的来源、非有限标签、Teacher 执行动作行和不符合现有可恢复窗口合同的样本。Anchor 抽样先按球序再按阶段。每批依次含 614 条正常专家、410 条扰动专家、384 条普通在线、256 条步态窗口、256 条真实 Teacher 纠偏和 128 条 Anchor。优化仍只更新 Conditional Prior，继续使用原有分组动作损失和 0.1 latent 系数。固定 Anchor 探针每次抽取同一批训练标签，正式验证任务从出生帧运行 Student，保持 790D Condition、64D latent、10 帧 History、显式 Command 和冻结模块。 [RSI 采集与采样](../src/supermimic/sugarv2/student_rsi.py) · [Teacher 分支与批混合](../src/supermimic/sugarv2/student_gait_recovery.py) · [Anchor 完整性校验](../src/supermimic/sugarv2/student_dagger.py)

## 技术短测和停止点

实际运行目录为 `logs/m1_multiball/cvae_student_dynamic_rsi_anchor_20261229_194124`。第 30978 块完成 300.16 秒额外训练。困难池在短测末达到启用门槛，因此从该块续跑技术补测。收到暂停指令后，在第 31030 块安全保存。该块记录的额外训练时间为 **333.04 秒**。正式 180 分钟训练尚未启动。 [技术审计和逐场结果](results/m1_cvae_student_dynamic_rsi_anchor/technical_audit.json)

| 初始化来源 | 五分钟短测 | 困难池启用后的补测 | 补测实际占比 |
| --- | ---: | ---: | ---: |
| 完整任务起点 | 892 | 114 | 29.77% |
| Teacher Reference RSI | 1,885 | 138 | 36.03% |
| Student Visited RSI | 305 | 42 | 10.97% |
| Student Failure RSI | 0 | 89 | 23.24% |

五分钟内有 753 次困难启动请求由 Teacher Reference RSI 补足。到停止点，两个动态池分别持有 **2,440／37** 个快照。访问池执行了 45,518 次有界替换。按球序保存的访问／困难快照为 **694／9、620／13、606／7、520／8**。审计核对了第二至第四球快照中的前序球投放标记。快照覆盖 127 个训练布局，与固定 20 场验证集合的交集为 0。

Teacher 在 56 个新候选中接受 37 个，其中 15 个来自触发前 10–22 步的已存快照。困难池的 89 次实际初始化中有 59 次为重复抽到同一物理状态，已结算 58 个局部窗口，其中 29 个达到恢复判据。一个第三球困难状态启动 10 次、已结算 9 次，九次均失败。其难度随局部失败增加。现有短窗可验证重复采样，长期恢复率仍待分阶段评估。

两个动态池共核对 **436 次**恢复后的首帧 Teacher 标签。第 30978 块停止并恢复后，审计逐项比对了物理状态、完整动态池及采样状态、固定 Anchor 引用。Anchor 的 126,762 条有效行来自第 30499 块的 131,072 条在线库存，逐项核对输入和已有 Teacher 标签。两段合计 **2,124 次**更新均使用完整的六源配额，共 271,872 条 Anchor 抽样，每个球序 67,968 条。采集到 4,349,952 条有效物理转移，无效转移为 0。49 项 CVAE、DAgger、动态多球和物理有效性相关测试通过。

| 固定 20 场无扰动评估 | 30499 基线 | 30978 技术短测 | 31030 停止点 |
| --- | ---: | ---: | ---: |
| 首球抓取 | 19/20 | 13/20 | 18/20 |
| 首球投放 | 18/20 | 10/20 | 7/20 |
| 第二球投放 | 3/15 | 0/15 | 0/15 |
| 第三球投放 | 2/10 | 0/10 | 0/10 |
| 第四球投放 | 0/5 | 0/5 | 0/5 |
| 总投放 | 23/50 | 10/50 | 7/50 |
| 完整任务 | 7/20 | 4/20 | 3/20 |
| 固定 Anchor 腿目标 RMSE（rad） | 0.06178 | 0.05876 | 0.05951 |
| 固定 Anchor latent MSE | 0.07572 | 0.07003 | 0.06995 |

表中完整任务评估均由 Student 从完整任务起点运行。两个技术阶段的 Anchor 误差低于基线，同期完整闭环投放下降。+30、+60、+90、+120、+150 和 +180 分钟的正式 checkpoint、评估趋势和新策略同状态旋转结果均待正式训练。三个历史布局各保留转向前和首次摆腿两份真实快照，供只读诊断。 [730481](results/m1_cvae_student_dynamic_rsi_anchor/verification_snapshots/730481/physical_snapshots.pt) · [730578](results/m1_cvae_student_dynamic_rsi_anchor/verification_snapshots/730578/physical_snapshots.pt) · [730744](results/m1_cvae_student_dynamic_rsi_anchor/verification_snapshots/730744/physical_snapshots.pt)

| 已保存资产 | 实验目录内路径 |
| --- | --- |
| 五分钟技术短测 | `smoke/checkpoint_00030978/{student,state}.pt` |
| 暂停状态及技术阶段 Final | `smoke_verify/checkpoint_00031030/{student,state}.pt` |
| 技术阶段 Best（第 30499 块） | `smoke_verify/best.pt` |
| 固定 Anchor | `smoke/anchor_replay.pt` 与 `smoke/anchor_manifest.json` |

暂停状态 `state.pt` 的 SHA-256 为 `c72fbf7de19b8afebfa681df6a8d7d522a2001fb2bc4bcc1fd6cc03860de80a2`。Anchor 数据文件的 SHA-256 为 `547655f11aca17c498d8341de429508c61a76c2b8a0ba96332ba6394226cc050`。

## 训练与恢复命令

从实验主机的仓库根目录执行。实际续训时将 `run` 指向上述运行目录，直接使用从 `smoke_verify/latest` 恢复的命令。复现实验时各阶段使用新目录。`--max-minutes` 从第 30499 块已经累计的 15,602.197458 秒加上所需额外预算。短测从该块迁移一次，后续恢复沿用短测中固定的 Anchor。30 分钟边界始终以第 30499 块为原点。评测和保存耗时另计。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
ref="$base/cvae_teacher_transfer_20261228_104101"
pool="$base/cvae_student_adaptive_20261228_162612"
origin="$base/cvae_student_gait_recovery_20261229_000000/train/checkpoint_00030499/state.pt"
run="$base/cvae_student_dynamic_rsi_anchor_repro"
results=docs/results/m1_cvae_student_dynamic_rsi_anchor
assets=(--controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt"
  --clean "$ref/catalog" --teacher "$ref/rl/best/teacher.pt")
opts=("${assets[@]}" --envs 1024 --per-count 32 --dev-per-count 5 --batch 2048
  --pool "$pool/normal" --adaptive-normal "$pool/normal/alignment" --adaptive-disturbed "$pool/disturbed"
  --lr 1e-4 --collect-steps 8 --updates 4 --replay-capacity 131072
  --recent-fraction 0.5 --teacher-probability 0.2 --teacher-decay-steps 25000000
  --no-online-pool --gait-recovery --gait-coverage --student-rsi --anchor-fraction 0.0625
  --eval-env-batch 10 --eval-every-minutes 30 --checkpoint-every-minutes 30 --interval-from-resume)
budget() {
  "$py" -c 'import sys,torch
s=torch.load(sys.argv[1],map_location="meta",mmap=True,weights_only=True)
print((s["elapsed_s"]+float(sys.argv[2]))/60)' "$origin" "$1"
}
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$origin" \
  --anchor-init-from-resume --max-minutes "$(budget 300)" --output "$run/smoke"
# 困难池在五分钟末达到容量门槛。计划补测至累计额外 345 秒。
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$run/smoke/latest" \
  --max-minutes "$(budget 345)" --output "$run/smoke_verify"
"$py" scripts/audit_m1_student_dynamic_rsi_anchor.py --origin "$origin" \
  --smoke "$run/smoke" --smoke-extension "$run/smoke_verify" --output "$run/smoke_audit.json"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$run/smoke_verify/latest" \
  --max-minutes "$(budget 10800)" --output "$run/train"

# 如需中途安全停止，创建 "$run/train/stop_requested"，等 latest 更新后再执行恢复。
# "$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$run/train/latest" \
#   --max-minutes "$(budget 10800)" --output "$run/restart"

"$py" scripts/audit_m1_student_dynamic_rsi_anchor.py --origin "$origin" \
  --smoke "$run/smoke" --smoke-extension "$run/smoke_verify" \
  --train "$run/train" --output "$run/experiment_audit.json"
"$py" -u scripts/m1_student_dagger.py assess "${assets[@]}" --batch 10 \
  --student "baseline=$(dirname "$origin")/student.pt" \
  --student "best=$run/train/best.pt" --student "final=$run/train/final.pt" --output "$run/assessment"
for phase in best final; do
  "$py" -u scripts/compare_m1_post_release_recovery.py "${assets[@]}" \
    --student "$run/train/$phase.pt" --snapshots-from "$results/verification_snapshots" \
    --output "$run/paired_$phase"
done
~~~
