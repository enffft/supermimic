# M1 状态条件化专家与双目标蒸馏

## 1. 实验问题与初始化

此前冻结 Action Decoder 只训练 Prior 的实验，可以联合拟合八个困难旋转。原参考 Teacher 接管严重偏离状态时，两个 Student 的旋转窗通过率均为零。前者验证了局部可学习性，后者测量了固定参考 Tracker 的可恢复边界。这里分别检验参考重规划能否让同一 Teacher 完成实际任务事件，以及双目标蒸馏能否将这些行为迁移到原 Command 协议下的 Student。 [系统审计](m1_teacher_student_distillation_audit.md) · [局部学习](m1_cvae_student_local_learning_diagnosis.md) · [参考结构](m1_reference_structure_audit.md)

沿用 20 个独立验证布局，每类球数各五场，共 50 球。下表的首抓对应已有协议的有效首球抓取和抬升。D 和解冻 Decoder 的策略均使用自身 Prior 闭环执行，并沿用已有的辅助抓取和参考夹爪评测协议。

| 策略 | 首抓／20 | 首投／20 | 次投／15 | 三投／10 | 四投／5 | 总投／50 | 完整／20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30499 | 19 | 18 | 3 | 2 | 0 | 23 | 7 |
| C3000 | 10 | 10 | 0 | 0 | 0 | 10 | 2 |
| D3000 | 9 | 9 | 1 | 1 | 0 | 11 | 1 |
| Decoder3000 | 11 | 9 | 1 | 0 | 0 | 10 | 2 |

D3000 有 14 场抓取结束超时、4 场严重失跟、1 场掉球。Decoder3000 分别为 10、7、1 场。D 获得一例第三球投放，同时完整任务数低于 30499。正式训练初始化选用完整的 30499 Student、AdamW 和兼容运行状态。33662 只提供原 Teacher 验证过的 RSI 快照及持久纠偏标签。 [历史与 C 数据](m1_teacher_student_distillation_audit.md) · [D 和 Decoder 原始评测](results/m1_adaptive_expert_distillation/birth_initial.json.gz)

## 2. 专家参考与物理执行

```mermaid
flowchart TD
    S[Student 物理执行] --> B[物理状态池和偏离候选]
    B --> S
    B --> O[原参考 Teacher 分支]
    O -->|原参考成功| C[统一纠偏库]
    O -->|局部恢复失败| A[独立分支公平重试原参考]
    A -->|原参考成功| C
    A -->|未达到任务事件| R[实测状态局部重规划]
    R --> T[冻结 Teacher 物理验证]
    T -->|真实任务事件通过| C
    S -->|近参考且合法的实际访问标签| C
    F[基础专家库] --> U[独立平均的双目标监督]
    C --> U
    U --> S
```

(1) 规划起点来自原始物理快照。恢复机器人和球的 qpos/qvel、Gate、上一动作、控制量、History、参考时钟和 Reward 状态，并逐字段核对。审计快照另外恢复 solver warmstart。在线分支仍遵循当前动态 RSI 快照合同。规划器读取实测机身姿态与速度、腿臂关节及速度、TCP 位姿与速度、夹爪、轮地接触、各球位置与速度、当前球序、持球及释放状态。物理 rollout 从同一快照启动。

(2) `Timeline` 先生成连续制动，再复用导航、旋转、接触调度、轮速求解、整身 IK 和 TCP 路径。制动段继承实测轮迹与在途摆动。接近同一任务的安全合流点后接回原参考余段，保持稳定抓取、抬升、投放、撤离等模板。参考首帧机身位姿和速度、关节速度、夹爪与 TCP 来自实测状态。轮转角使用周期坐标，Teacher 的运动输入使用轮速。合成后检查腿关节范围、支撑数量、路径及碰撞。大幅移动的目标球、已掉落载荷、支撑不足和无安全合流点可以拒收。

(3) 合流后移动原事件、抬升限帧和篮筐转向结束索引。Teacher 的 Future Reference、6D Command 和控制时钟从同一个替换后的 Bank 取值，History 与 4D Task 逐帧来自真实物理执行。参考末端仍由 Motion Bank 的有效时间和 Gate 限制。Student 原有 790D Condition、64D Prior、冻结 Decoder 和 50 Hz Motor23 保持原合同。主评测的 Command 来自原参考，重规划只用于独立专家分支。 [状态桥接与接触](../tools/ball_collection/state_conditioned_reference.py) · [同状态物理分支](../src/supermimic/sugarv2/adaptive_expert_recovery.py)

## 3. 重规划物理门禁

从归档审计按原策略、案例和控制步重放并提取快照。45 个快照按 qpos、qvel、Gate、History 精确去重后仍为 45 个，来自九个训练布局。41 个严重偏离快照沿用归档分母，余下四个为两例近参考和两例早期动作偏离。没有验证布局。原参考和重规划共用冻结 Teacher、同一物理初态和相同 1,500 步／30 秒 rollout 上限。空载以新出现的真实稳定抓取并抬升为通过。持球以稳定投放后的安全撤离和进入下个任务或终局成功为通过。该判据与前次审计的原旋转窗口统计属于不同任务事件。

| 严重偏离来源 | 快照 | 原参考达成真实事件 | 重规划通过几何 | 重规划达成真实事件 |
| --- | ---: | ---: | ---: | ---: |
| 30499 | 19 | 1 | 11 | 11 |
| 33662 | 22 | 0 | 14 | 14 |
| 总计 | 41 | 1 | 25 | 25 |
| 空载 | 25 | 1 | 25 | 25 |
| 持球 | 16 | 0 | 0 | 0 |

严重面板有 24 个配对改善，零个配对退化，双侧精确 McNemar (p=1.19\times10^{-7})。快照在布局和轨迹内相关，因此检验只作为当前面板的配对门禁。25 个通过重规划几何筛查的严重状态中，原参考成功 1/25，重规划成功 25/25。没有额外的专家或物理可达性判定器，无法把几何筛查未通过的 16 例解释为物理上不可恢复。

正常和早期偏离对照为原参考 4/4、单独重规划 1/4。部署在训练的专家分支保留原参考优先，只有原参考未达标才切换，因此在该面板上可以保留原参考的四个成功对照。重规划门禁覆盖严重空载转向和重新接近。持球的 16 例均由前臂第七连杆与球的几何交叠拒收。控制组另外有一例同类几何拒收、两例几何通过但未达物理任务事件。

对严重快照，规划尝试平均 0.74 秒。几何通过例的接触规划、腿 IK、臂 IK、几何检查中位数分别为 0.355 秒、0.00006 秒、0.044 秒、0.251 秒。25 个成功配对的重规划分支达到任务事件中位数为 880 步，原分支停止中位数为 956 步。成功样本的前向执行时间另见逐例日志，程序按分支批计时。成功样本首次稳定对角支撑的中位数为第 133 步，稳定对角交替中位数为 8 次，转向段 yaw 速度 RMSE 中位数为 0.0494 rad/s。交接时 XY、航向和 TCP 误差中位数分别为 5.1 mm、0.0033 rad 和 8.2 mm。相同 History 下，新旧首帧 Command 的 yaw 分量平均绝对差为 0.367 rad/s，TCP 三分量平均绝对差为 15.6、20.3 和 23.6 mm，部署端 Command 分布差异需要与 Student 学习效果分开测量。 [门禁及逐快照结果](results/m1_adaptive_expert_distillation/teacher_recovery.json.gz) · [物理通过率与时长图](results/m1_adaptive_expert_distillation/teacher_recovery.png)

## 4. 蒸馏训练实现

| 历史组件 | 现行职责 |
| --- | --- |
| 正常与扰动专家 | 基础专家库的固定分片。沿用 Teacher、参考顺序、物理池和来源合同。 |
| 固定 Anchor | 校验 30499 来源、Teacher、参考合同及 SHA-256 后并入基础库。每次基础采样的来源概率为 0.50 正常、0.35 扰动、0.15 历史 Anchor。 |
| Online DAgger 与步态窗口 | 实际 Student 执行行进入统一库，保留步态和偏离标记。窗口标记提升权重，亦可触发隔离验证。 |
| Teacher Branch 与持久 Recovery | 已通过验证的两类历史纠偏标签迁移。新原参考恢复行进入同一张数据表的有界验证区。 |
| Replanned Teacher | 单独 worker，每批最多两条困难快照，先做原参考真实分支。新参考必须达到实际任务事件，成功行保留各帧真实 Condition 和执行来源。 |
| Birth、Reference、Visited、Failure RSI | 物理状态池使用原快照合同，初始抽样概率分别 40%、30%、15%、15%。保留实际恢复结果驱动的困难度。 |

统一纠偏库有 131,072 个普通槽和 8,192 个经验证的保留槽。在线流量无法覆盖保留槽。按球序及阶段的逆平方根频率平衡覆盖，加权步态偏差及验证来源。关联的 Failure RSI 具备足够当前 Student 实践次数后，闭环结果更新其相对抽样权重。重规划独占可恢复状态继续保留对应物理快照和局部参考资产，原参考 RSI 仍使用原 Command，因此这类状态不加入原参考重置分布。每次采样记录实际基础来源、纠偏来源、验证行数及球序阶段分布。

两个目标分别计算 ((L_{leg}+L_{wheel}+L_{arm})/3+0.1L_{latent})，各取均值后以 0.5 和 0.5 合并。常规 Batch 为 1,024 基础行与 1,024 纠偏行，单次 AdamW 更新，学习率 (10^{-4})。纠偏行不足时无放回采用实际可用数量并以基础行补足。可配置交替模式逐目标各更新一次，当前短训使用联合加权。启动时没有将 33662 的网络、AdamW 或活动仿真现场写入当前训练。

旧训练入口仍可加载和复现实验。新入口沿用已有 Gait/RSI 的采集、恢复和事件统计路径，但基础与纠偏目标由新采样器组织。完整 checkpoint 保留 Prior、AdamW、物理状态、抽样 RNG、统一库及待处理分支。异步批次完成的壁钟时机可能影响恢复后首次采样。 [双目标与统一库](../src/supermimic/sugarv2/student_adaptive_expert.py) · [训练入口](../src/supermimic/sugarv2/student_dagger_train.py)

## 工程验收

56 项回归通过，覆盖旧运动参考的因果接触调度、原 RSI 和 DAgger 合同、纠偏保留行覆盖与恢复、来源归属、非法监督拒绝、独立均值与交替更新。旧 30499 的完整开发基线再次得到 19 首抓、23 球投放和 7 场完成。一次技术启动尝试改变评测时长，被原 checkpoint 合同拒绝，此后按原 11,100 步评测配置执行。

启用 worker 的 smoke 完成 240 秒有效训练、261 个采集块、2,138,112 个实际 transition 和 1,044 次更新，无数值故障。每次实际更新采样 1,024 条基础行和 1,024 条纠偏行。纠偏梯度输入累计包含 Student 实访 891,513 条、原参考 Teacher 171,226 条、重规划 Teacher 6,317 条。入库前使用独立物理分支。32 次原参考短分支通过 25 次，增加 1,485 条验证行。四个较长分支在原参考下均未成功，其中两例持球状态经重规划完成真实投放和任务切换，提供 816 条验证行。另外两例分别因过晚无安全合流点及目标球已移位拒收。四种 RSI 启动计数为 893、611、315、319。两个通过的在线持球分支在参考首帧逐元素复核了根位置、根姿态、腿臂夹爪位置及全关节速度，最大差均为零。原有 Teacher 标签对齐回归继续覆盖观测、参考和动作合同。

| 配置 | 端到端实际 transition/s 中位数 | 物理采集 transition/s 中位数 | 进程平均占用核数中位数 | GPU 利用率中位数 |
| --- | ---: | ---: | ---: | ---: |
| 历史六源持久 Replay，正式起始约四分钟 | 13,755 | 29,781 | 4.35 | 10% |
| 双目标，无重规划 worker | 11,185 | 26,311 | 3.81 | 16% |
| 双目标，有重规划 worker | 11,247 | 27,004 | 3.79 | 14% |

新配置端到端中位数较历史约低 18%。优化阶段中位数从 60 ms 增至 82 ms，物理采集约低 9%。两种新配置之间的差异不足以分离 worker 成本、不同状态分布与系统负载。两个目标增加了一次 Prior 前向的调用和独立抽样，恢复 worker 则单独消耗 36.9 秒壁钟处理四个候选。带 worker 的 smoke 中，进程 RSS 中位数为 6.92 GiB，CUDA 分配峰值中位数约 82 MiB。有效训练区间之外另有约 237 秒评测和写盘开销。两个技术配置的终点均为 3 球投放和 3 场完成，分别执行 1,076 和 1,044 次更新。持球阶段失跟在启用及关闭重规划时均已出现。 [技术统计与训练测量](results/m1_adaptive_expert_distillation/training_metrics.json.gz)

## 30 分钟正式结果

正式段完成 1,800.1 秒有效训练。30 分钟完整 checkpoint 为 `checkpoint_00033014/state.pt`。本次正式 Best 与 Final 同属第 33014 次迭代，Best 按沿用的无扰动与中等扰动综合开发排名选择。下表仅列无扰动固定 20 场的主要任务成绩。

| Checkpoint | 首抓／20 | 首投／20 | 次投／15 | 三投／10 | 四投／5 | 总投／50 | 完整／20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30499 基线与初始化 | 19 | 18 | 3 | 2 | 0 | 23 | 7 |
| 31394，10 分钟 | 20 | 5 | 0 | 0 | 0 | 5 | 4 |
| 32204，20 分钟 | 20 | 13 | 0 | 0 | 0 | 13 | 5 |
| 33014，30 分钟 Best／Final | 20 | 18 | 2 | 0 | 0 | 20 | 7 |

10、20、30 分钟有 16、15、11 场以严重失跟结束，其中失跟前已经抓起且仍未释放当前球的分别为 15、7、4 场，30499 为 1 场。Final 的其他两个失败分别为抓取末端超时和辅助抓持掉落。Final 的 730578 恢复到完成两个球，30499 在该场投放一个。730481 与 30499 一样在首投后因第二球接近时严重失跟结束。730744 从 30499 完成两球退化到首投后第二球抓取超时。Anchor 固定腿 RMSE 从 0.06178 降至 0.05543 rad，与长期投放的下降同时发生。 [逐场任务与阶段结果](results/m1_adaptive_expert_distillation/birth_formal.json.gz)

正式段累计收集 20,602,880 个 transition，完成 10,060 次 AdamW 更新，数值故障为零。基础目标累计抽取 10,301,440 条，其中正常 5,150,652 条、扰动 3,605,606 条、历史 Anchor 1,545,182 条。纠偏目标同样抽取 10,301,440 条，分别为实际 Student 状态 6,983,112 条、原参考 Teacher 3,044,536 条、重规划 Teacher 273,792 条。重规划行约占纠偏抽取的 2.66%，按 0.5 权重折算为总损失平均行权重的约 1.33%。这是数据暴露量。

312 个原参考短分支通过 217 个，入库 13,388 条。异步 worker 完成 67 个扩展评估，其中 16 个用原参考即可达到实际任务事件。余下 51 个中重规划通过 7 个，产生 3,048 条新参考纠偏。其中五个从持球运输或对准阶段物理恢复，两个从空载运动阶段恢复。44 个重规划拒收包括目标球移动或偏移 24 个、没有安全合流点 16 个、碰撞 4 个。新参考行按 worker 总壁钟生成约 11.9 条／秒，按正式训练有效时间约 1.69 条／秒。正式端到端吞吐中位数为 13,145 transition/s，较历史 13,755 低约 4.4%。主训练和独立分支使用同一冻结 Teacher，Student 连续采集并更新。 [训练测量和每批样本来源](results/m1_adaptive_expert_distillation/training_metrics.json.gz)

正式 RSI 启动次数为 Birth 7,468、Reference 5,699、Visited 2,860、Failure 2,725。每类都实际参与重置。与主评测相比，这些计数仅衡量训练状态分布。已验证纠偏行的滚动保留区和在线标签区具有各自独立的容量上限。

### 固定旋转与新 Command 对照

旋转完整通过要求到达对应参考窗末端、有效交替至少两次、Yaw Rate RMSE ≤0.16 rad/s 并且首摆成功。Yaw RMSE 均值只统计覆盖完整参考窗的案例，分母在表内标明。

| 时间 | 原共享难例 | 原新难例 | 首摆 | 平均有效交替 | 完整窗 Yaw RMSE（rad/s） | 正常旋转 | 其余历史难例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 分钟 | 0/4 | 0/4 | 0/8 | 2.25 | 0.1421（3） | 2/2 | 0/2 |
| 10 分钟 | 0/4 | 0/4 | 0/8 | 1.25 | 0.1043（2） | 2/2 | 0/2 |
| 20 分钟 | 0/4 | 0/4 | 0/8 | 0.63 | 0.0807（1） | 1/2 | 0/2 |
| 30 分钟 | 0/4 | 0/4 | 0/8 | 1.13 | 0.1203（2） | 2/2 | 0/2 |

额外选择三条在线生成且 Teacher 通过的训练布局局部参考。两款 Student 均从同一快照启动并独立执行。30499 使用原 Command 通过 1/3，使用重规划 Command 通过 2/3。33014 分别为 1/3 和 1/3。布局 730776 中，30499 跟踪新参考成功，33014 使用同一新参考仍失败。该批对照支持规划可提供额外帮助，同时显示 30 分钟训练未将这种帮助稳定转为 Student 能力。 [固定旋转结果](results/m1_adaptive_expert_distillation/fixed_rotations.json.gz) · [同状态新旧 Command 对照](results/m1_adaptive_expert_distillation/student_command_probe.json.gz) · [训练图](results/m1_adaptive_expert_distillation/training_progress.png)

### 30 分钟阶段结论

1. **专家纠偏边界扩大。** 相同冻结 Teacher 在 41 个严重状态上的真实恢复从 1 个增至 25 个。改善来自空载。严重持球面板没有通过几何验证，较早的在线持球偏离有成功例。
2. **训练回路能产出并利用有效标签，策略迁移仍未成立。** 正式运行生成并反复抽到实物理重规划标签，但固定困难旋转始终为 0/8。同一新 Command 下，最终策略在三个已验证训练快照上的通过率低于原 30499。当前结果未支持更高的 Teacher 技能迁移效率。
3. **基础技能在后半程部分恢复。** 30 分钟首抓、首投、正常旋转和完整任务数回到或达到 30499 的水平。第二球和第三球能力仍低于基线。按最初约定的整体恢复条件未触发额外 20 分钟。随后按用户追加的观察要求保留同一 Batch、数据池和优化器，再进行 30 分钟续训。

## 复现实验

正式有效时钟使用 30499 累计秒数加 1,800 秒。开发评测与 checkpoint 写盘单独记账。命令中的 `run` 指向新目录。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
teacher_run="$base/cvae_teacher_transfer_20261228_104101"
pool="$base/cvae_student_adaptive_20261228_162612"
origin="$base/cvae_student_gait_recovery_20261229_000000/train/checkpoint_00030499/state.pt"
dynamic="$base/cvae_student_dynamic_rsi_training_20261229_201603/restart_20261230_000000/train/checkpoint_00051162/state.pt"
persistent="$base/cvae_student_persistent_recovery_20261230_1030"
best="$persistent/train/checkpoint_00032728/state.pt"
seed="$persistent/train/checkpoint_00033662/state.pt"
anchor="$base/cvae_student_dynamic_rsi_anchor_20261229_194124/smoke/anchor_manifest.json"
local="$base/cvae_student_local_learning_20261230_092618"
audit="$base/cvae_distillation_audit_20261230_211659"
run="$base/cvae_adaptive_expert_repro"
mkdir -p "$run"
assets=(--controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt" --clean "$teacher_run/catalog"
        --teacher "$teacher_run/rl/best/teacher.pt")
physical=("${assets[@]}" --historical "$origin" --best "$best" --final "$seed" --diagnosis "$local")
audit_args=("${physical[@]}" --dynamic "$dynamic" --output "$audit")
opts=("${assets[@]}" --envs 1024 --per-count 32 --dev-per-count 5 --batch 2048
  --pool "$pool/normal" --adaptive-normal "$pool/normal/alignment" --adaptive-disturbed "$pool/disturbed"
  --lr 1e-4 --collect-steps 8 --updates 4 --replay-capacity 131072 --recent-fraction 0.5
  --teacher-probability 0.2 --teacher-decay-steps 25000000 --no-online-pool
  --gait-recovery --gait-coverage --student-rsi --eval-env-batch 10 --adaptive-expert
  --foundation-anchor-manifest "$anchor" --correction-seed "$seed"
  --eval-every-minutes 10 --checkpoint-every-minutes 10 --interval-from-resume)
budget() {
  "$py" -c 'import sys,torch
state=torch.load(sys.argv[1],map_location="meta",mmap=True,weights_only=True)
print((state["elapsed_s"]+float(sys.argv[2]))/60)' "$1" "$2"
}
for arm in D3000 decoder3000; do
  "$py" scripts/audit_m1_distillation_physics.py tasks "${audit_args[@]}" \
    --candidate "$arm" --evaluation-output "$run/eval_$arm"
done
"$py" scripts/audit_m1_replanned_recovery.py capture "${physical[@]}" --output "$run/replan"
"$py" scripts/audit_m1_replanned_recovery.py compare "${physical[@]}" --output "$run/replan"
gate="$run/replan/gate.json"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --replanned-recovery-gate "$gate" \
  --resume "$origin" --restart-interval-clock --max-minutes "$(budget "$origin" 240)" \
  --output "$run/smoke_gate"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --replanned-recovery-gate "$gate" \
  --resume "$origin" --restart-interval-clock --max-minutes "$(budget "$origin" 1800)" \
  --output "$run/train"
for checkpoint in "$run"/train/checkpoint_*; do
  iteration="${checkpoint##*_}"
  "$py" scripts/audit_m1_distillation_physics.py panel "${audit_args[@]}" \
    --candidate "adaptive_$iteration" --candidate-checkpoint "$checkpoint/student.pt" \
    --evaluation-output "$run/panel_$iteration"
done
"$py" -m pytest -q tests/test_m1_adaptive_expert.py tests/test_m1_causal_reference.py \
  tests/test_m1_student_recovery_replay.py tests/test_m1_student_rsi.py tests/test_m1_student_dagger.py \
  tests/test_m1_cvae_command_latent.py tests/test_m1_tracking_validity.py
```

主任务评测使用 `development_*/results.json` 中的无扰动 `scenes`。每个策略均使用相同 20 个出生布局、原 Command、参考夹爪协议和 11,100 步上限。额外的同状态 Planner-assisted 对照分别对原始 30499 与最终权重运行，并为每个策略比较原 Command 与重规划 Command。

```bash
branches=()
while IFS= read -r path; do branches+=(--branch "$path"); done < <(
  find "$run/train/replanned_recovery" -name 'reference_*.pt' | sort | head -3
)
"$py" scripts/audit_m1_replanned_recovery.py student "${physical[@]}" \
  "${branches[@]}" --student "historical=$(dirname "$origin")/student.pt" \
  --student "adaptive=$run/train/final.pt" --output "$run/student_replanning_probe_repro"
```

## 运行资产与续训

实际运行目录为 `/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_adaptive_expert_20261230_220044`。其中 `replan_verified` 保存最后的物理门禁、快照、逐状态 JSON 和离线验证成功轨迹。`smoke_gate` 保存技术验收的完整训练状态，`smoke_gate_metrics.json` 保存其汇总。正式训练的 `train/training.jsonl` 含每次更新的来源行数，`train/teacher_gait_recovery.jsonl` 含原参考短分支数据，`train/replanned_recovery/reference_*.pt` 保存线上物理通过的局部参考和对应快照。`panel_*/panel.json` 保存固定旋转面板。

下列命令提供另外两小时有效训练的续训入口，把 7,200 改为 10,800 即可使用三小时预算。续训时保持原区间时钟、训练合同和门禁文件。该命令留待实验结果审查。

```bash
run="$base/cvae_adaptive_expert_20261230_220044"
gate="$run/replan_verified/gate.json"
resume="$run/train/latest/state.pt"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" \
  --replanned-recovery-gate "$gate" --resume "$resume" \
  --max-minutes "$(budget "$resume" 7200)" --output "$run/continue_2h"
```

实现提交 `194701aceb0cec4eac7dc745c07228db016847b0`。现有 Motion Bank、Teacher 文件和历史 Student checkpoint 均沿用原路径。

- 参考生成的状态初始化、接触和合成。[state_conditioned_reference.py](../tools/ball_collection/state_conditioned_reference.py) · [contact_planner.py](../tools/ball_collection/contact_planner.py) · [synthesis.py](../tools/ball_collection/synthesis.py)
- 统一监督、独立 Teacher 分支和 checkpoint 接线。[student_adaptive_expert.py](../src/supermimic/sugarv2/student_adaptive_expert.py) · [adaptive_expert_recovery.py](../src/supermimic/sugarv2/adaptive_expert_recovery.py) · [student_dagger_train.py](../src/supermimic/sugarv2/student_dagger_train.py) · [student_gait_recovery.py](../src/supermimic/sugarv2/student_gait_recovery.py) · [student_rsi.py](../src/supermimic/sugarv2/student_rsi.py) · [tracking_rsi.py](../src/supermimic/sugarv2/tracking_rsi.py)
- 训练、评测和回归入口。[m1_student_dagger.py](../scripts/m1_student_dagger.py) · [audit_m1_distillation_physics.py](../scripts/audit_m1_distillation_physics.py) · [audit_m1_replanned_recovery.py](../scripts/audit_m1_replanned_recovery.py) · [test_m1_adaptive_expert.py](../tests/test_m1_adaptive_expert.py)

## 追加 30 分钟续训

续训起点为正式第 30 分钟的 `train/checkpoint_00033014/state.pt`。恢复后重存的同迭代 checkpoint 与源一致，包括完整 Student、AdamW、物理现场、采集器、RSI 条目及候选、抽样 RNG、已验证纠偏区及尚未完成的专家分支。普通纠偏区等距检查了 4,096 行。20 场无扰动验证逐项一致。续训保留原评测时钟原点，并在累计 40、50、60 分钟保存。 [恢复逐项核验](results/m1_adaptive_expert_distillation/continue_resume_verification.json)

```bash
run="$base/cvae_adaptive_expert_20261230_220044"
gate="$run/replan_verified/gate.json"
resume="$run/train/checkpoint_00033014/state.pt"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" \
  --replanned-recovery-gate "$gate" --resume "$resume" \
  --max-minutes "$(budget "$resume" 1800)" --output "$run/continue_30"
```

追加段在收到停训要求后使用训练入口的 `stop_requested` 退出。梯度更新止于第 35364 次迭代，累计有效训练 3,453.8 秒，约 57 分 34 秒。追加段有效训练约 27 分 34 秒。退出流程完成同一 20 场开发评测并写出完整状态。续训的独立固定旋转面板评测未启动，表内没有 60 分钟结果。

| 累计有效时间 | 迭代 | 首抓／20 | 首投／20 | 次投／15 | 三投／10 | 四投／5 | 总投／50 | 完整／20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 分钟，续训起点 | 33014 | 20 | 18 | 2 | 0 | 0 | 20 | 7 |
| 40 分钟 | 33896 | 20 | 11 | 2 | 0 | 0 | 13 | 5 |
| 50 分钟 | 34714 | 17 | 7 | 0 | 0 | 0 | 7 | 3 |
| 57 分 34 秒，停止点 | 35364 | 20 | 13 | 0 | 0 | 0 | 13 | 4 |

停止点的 16 场失败中，14 场是严重失跟，2 场是抓取结束超时。8 场严重失跟发生在当前球已抬升、未释放时。730481 与 730578 各投放一球后在第二球阶段严重失跟。730744 在首球抬升后、释放前严重失跟。Anchor 固定腿 RMSE 进一步降至 0.05232 rad，仍与真实持球和投放退化同时出现。综合开发排名的本轮 Best 保持为 33014。 [续训逐场及扰动评测](results/m1_adaptive_expert_distillation/birth_continuation.json.gz) · [累计任务曲线](results/m1_adaptive_expert_distillation/continuation_progress.png)

追加段累计 19,251,200 个 transition、9,400 次 AdamW 更新，无数值故障。实际纠偏抽取为 Student 实访 6,309,585 条、原参考 Teacher 2,814,729 条、重规划 Teacher 501,286 条。69 个扩展专家候选中，17 个由原参考完成任务事件，52 个进入重规划尝试，11 个通过几何，10 个通过闭环任务，产出 3,370 条新参考监督。几何拒收中，26 个目标球已移动或偏移、12 个没有安全合流点、2 个与球碰撞、1 个轮目标超出工作区。另有一例通过几何后没有完成闭环任务。追加段端到端吞吐中位数为 13,035 transition/s。两段共完成 19,460 次更新、39,854,080 个实际 transition 和 775,078 次重规划标签抽取。两段保存时的冻结权重核对均通过。 [续训测量与停止状态](results/m1_adaptive_expert_distillation/continuation_summary.json.gz)

### 结论与保留策略

- **Q1，专家纠偏边界。** 重规划扩大了冻结 Teacher 在严重空载偏离上的真实恢复边界，原参考 1/41，重规划 25/41。严重持球面板为 0/16。在线出现了较早持球偏离下的成功投放和阶段切换。保留原参考优先、真实任务通过后才接纳标签的专家入口。
- **Q2，蒸馏。** 新框架能持续产生有效专家样本并执行监督更新。30 分钟固定困难旋转为 0/8，三条同状态新 Command 对照中，Final 通过 1/3，30499 通过 2/3。追加段提高了重规划标签的抽取占比，整任务仍发生退化。当前证据支持简化数据组织和物理验证，未支持更稳定的策略迁移。
- **Q3，技能保持和长时序。** 30 分钟保持了正常旋转、首球投放及完整任务数，后续球次未恢复到历史基线。停止点保有 20/20 首抓，但只有 13/50 总投放、4/20 完整任务，第二球投放为零。30499 继续作为原 Command 协议下的可靠基线。后续实验若重启，优先对固定的持球运输、投放后撤离和下一球接近窗口做匹配数据与更新预算的对照，用真实阶段衔接和完整任务来筛选训练改动。

### Checkpoint 与日志

以下均位于 `/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_adaptive_expert_20261230_220044`。

| 资产 | 路径 |
| --- | --- |
| 30 分钟 Best／Final 完整状态 | `train/checkpoint_00033014/state.pt` |
| 30 分钟 Best 和 Final 权重 | `train/best.pt`、`train/final.pt` |
| 40 与 50 分钟完整状态 | `continue_30/checkpoint_00033896/state.pt`、`continue_30/checkpoint_00034714/state.pt` |
| 追加段 Best 完整状态和权重 | `continue_30/best_state/state.pt`、`continue_30/best.pt`，均对应 33014 |
| 停止点完整状态与权重 | `continue_30/checkpoint_00035364/state.pt`、`continue_30/final.pt` |
| 停止点自动评测 | `continue_30/development_00035364/results.json` |
| 追加段训练、Teacher 与重规划日志 | `continue_30.log`、`continue_30/training.jsonl`、`continue_30/teacher_gait_recovery.jsonl`、`continue_30/replanned_recovery/` |
| 续训状态一致性检查 | `continue_resume_verification.json` |
