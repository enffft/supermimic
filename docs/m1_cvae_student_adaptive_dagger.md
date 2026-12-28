# M1 CVAE Student 扰动监督与自适应在线 DAgger

[多球阶段报告与最近复核](m1_cvae_student_multiball_report.md)

本实验使用新参考库迁移实验的 90 分钟 Best Teacher（block 6237）。Teacher SHA-256 为 `1b230d15ca146055eedc6defc1cc45758db7e526cf0a34f537b8b572a3db98ce`。参考布局沿用迁移实验的 960／20／20 划分。从训练集按球数等额抽 128 场进行专家采集与在线训练，使用全部 20 场固定验证布局比较策略。Test 划分保留。 [Teacher 迁移结果](m1_cvae_teacher_transfer_results.md) · [固定纠偏实验](m1_cvae_student_fixed_correction.md)

在线 DAgger 原计划 180 分钟。根据用户后续指令，在 90 分钟的定期完整 checkpoint 保存后结束在线训练，之后执行固定验证与报告整理。

## 控制合同

Student 从同一 Teacher 的 Conditional Prior 初始化，读取 10×78D History、4D Task 和 6D Command，以 tanh 均值输出 64D latent。Teacher Posterior 额外读取当前状态对应的未来参考。腿、轮、臂执行共享的冻结 Action Decoder。Teacher 全部参数、Student 的 Decoder 和 Jaw Head 冻结。损失为腿、轮、臂三个按物理动作范围归一化的组内 MSE 的均值，加 0.1 倍确定性 latent MSE。所有实验组均按同一参考夹爪和辅助抓取合同执行。任务标记、由参考和 Gate 生成的命令、以及仿真观测仍由原任务接口提供。

## 扰动与在线采样

- 正常监督和中段物理初始状态来自 Teacher 从出生开始成功完成的 MuJoCo 轨迹。首九个包含历史填充的控制步排除，随后每八步保存一条。RSI 保留真实机器人及球的位姿、速度、辅助抓持约束、时钟、Gate、上一动作和 History。现有 M1 快照接口未序列化 MuJoCo 原生 solver warmstart。
- 每个扰动短回合从真实 RSI 恢复，各施加一种运动扰动。平面速度和航向速度使用真实 qvel 脉冲，臂和轮使用 12 个控制步的有界电机目标脉冲。轻度／中度的中心量级依次为平面 0.09／0.17 m/s、偏航 0.20／0.38 rad/s、机械臂 0.045／0.085 rad、轮速 0.55／1.05 rad/s，再乘固定种子产生的 0.80–1.05 系数。扰动当下及随后重新读取实际物理状态并计算 Teacher 标签。每四步保留一条，只收录在恢复窗达到阈值且短回合无失败的轨迹。
- 监督期 AdamW 采用 1e-4、batch 2048、梯度范数上限 1.0，每批正常／扰动各 1024 条。每五分钟用每种球数一场的固定开发集进行正常、中度两组物理评估。Best 先按完整任务和投放数，再按扰动恢复数及速度，最后按固定正常验证损失。
- 在线阶段每块以最新 Student 权重采集 8 步，然后做 4 次梯度更新。每批 614 正常专家、410 扰动专家、1024 Student 在线标签。半数在线抽样优先当前块，显著偏离样本有优先抽样配额。接管样本在环中记录执行来源，在线半批仅抽取 Student 独立执行且通过偏离窗口筛选的样本。该窗口是几何误差代理，真实 Teacher 闭环可恢复比例只由扰动回放和实际接管测得。
- 接管使用短片段。偏离达到阈值的 1.5–4 倍且未进入严重偏离区间时可触发，持续 12–36 步，恢复后有 40 步冷却。接管环境数上限从 20% 在 2,500 万次环境转移内线性降到零。其余在线执行由 Student 控制。
- 出生初始化占 30%，其余以物理 RSI 启动。每个参考窗约一秒。按 0.995 的块级衰减统计访问和失败，将难度传播到前两个窗口。每种球数内保留 30% 均匀分量并限制单窗概率，球数分组均衡。训练还按窗记录跟踪误差、接管和接管恢复次数。这一机制借鉴 BeyondMimic 的失败 EMA、失败前窗口权重和均匀保底。 [BeyondMimic 论文](https://arxiv.org/abs/2508.08241) · [官方采样实现](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L207)
- 在线训练使用 1024 个环境、环容量 131072、50 Hz 控制。完整物理验证与 checkpoint 每 30 分钟执行。在线预算包含采集和更新，评估和存档另行计时。最终每个策略从出生对固定 20 场分别运行无扰动、轻度和中度。按布局固定扰动类型、参数和物理步数，所有策略均无接管，无 RSI。每场第 60 步计划第一次扰动，多球布局还在参考首球撤离帧加 45 个物理步计划第二次。若已终止，记为未暴露。
- 恢复误差阈值预先固定为底盘 XY 35 mm、yaw 5°、TCP 50 mm，扰动结束后 150 步内连续 15 步达标。报告同时给首次回到阈值的时间、暴露次数与确实越过误差带的次数。期满前的短窗口可能无法提供完整 15 帧。

## 数据与实测训练

正常专家完成 123/128 场，保存 82,653 条训练标签、13,612 条固定验证标签与 15,773 个真实 RSI 状态。正常训练集采集耗时 133.8 秒，扰动数据采集耗时 63.7 秒。
轻度专家回放 896/900 达到准入标准，诊断保留 4 个拒收回合。
中度专家回放 896/900 达到准入标准，诊断保留 4 个拒收回合。
合计 71,054 条扰动监督。抽样重算的正常／扰动标签分别为 64／960 条，latent 最大绝对差 1.1e-06，运动动作最大绝对差 5.2e-06。

| 数据来源 | 第一球 | 第二球 | 第三球 | 第四球 |
| --- | ---: | ---: | ---: | ---: |
| 正常监督 | 29,538 | 26,944 | 17,028 | 9,143 |
| 扰动监督 | 29,292 | 21,824 | 14,210 | 5,728 |
| 在线 Student 转移 | 47,606,684 | 22,279,305 | 11,922,624 | 5,649,623 |

监督训练 30.00 分钟，更新 234,943 次，评测额外耗时 126.8 秒。在线训练 90.02 分钟，完成 10,817 块、43,268 次更新和 88,612,864 条环境转移。采集与更新分别耗时 82.50 和 7.03 分钟，验证和存档额外耗时 1.34 分钟。无效转移 0 条，优化峰值梯度范数 0.254，PyTorch 峰值显存 88.4 MiB，进程 RSS 峰值 8.23 GiB。

在线标签中 87,458,236 条由 Student 独立执行，22.11% 超过跟踪阈值，95.36% 落入可采样纠偏窗口。全程 Teacher 执行 1.30% 的有效控制步。
从首个到末次困难采样存档，概率最高的 10% 窗口的累积概率从 30.4% 变为 30.1%。末次累计分配 39,800 个接管片段，其中 19,441 个达到接管退出的恢复条件。各窗统计及逐球 RSI 起点见结构化结果。

[专家数据与扰动诊断](results/m1_cvae_student_adaptive/expert_coverage.json) · [训练与采样指标](results/m1_cvae_student_adaptive/training.json) · [困难采样检查点](results/m1_cvae_student_adaptive/sampling.json)

![Latent、分组动作和完整任务曲线](results/m1_cvae_student_adaptive/training_curves.png)

![在线纠偏覆盖、接管和窗口阶段失败曲线](results/m1_cvae_student_adaptive/online_coverage.png)

## 固定物理状态与闭环验证

| 参数 | 固定正常验证 latent MSE | 腿 RMSE (rad) | 轮 RMSE (rad/s) | 臂 RMSE (rad) |
| --- | ---: | ---: | ---: | ---: |
| initial | 0.0394718 | 0.0329554 | 0.570249 | 0.0370769 |
| adapt_best | 7.489e-05 | 0.00147101 | 0.0289646 | 0.000891121 |
| online_best | 0.00163502 | 0.00833155 | 0.126979 | 0.0046204 |
| online_final | 0.00163502 | 0.00833155 | 0.126979 | 0.0046204 |

| 策略／条件 | 完整任务 | 投放 | 第二球捕获／投放 | XY RMSE | Yaw RMSE | TCP RMSE | 阈值恢复／暴露 | 恢复耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher Posterior／无扰动 | 20/20 | 50/50 | 15／15（共 15） | 6.1 mm | 0.15° | 7.6 mm | — | — |
| Teacher Posterior／轻度 | 20/20 | 50/50 | 15／15（共 15） | 6.1 mm | 0.15° | 7.5 mm | 35/35 | 0.00 s |
| Teacher Posterior／中度 | 20/20 | 50/50 | 15／15（共 15） | 6.1 mm | 0.15° | 7.6 mm | 35/35 | 0.00 s |
| 原始 Conditional Prior／无扰动 | 0/20 | 0/50 | 0／0（共 15） | 102.2 mm | 20.58° | 309.3 mm | — | — |
| 原始 Conditional Prior／轻度 | 0/20 | 0/50 | 0／0（共 15） | 105.4 mm | 21.50° | 278.3 mm | 5/20 | 0.00 s |
| 原始 Conditional Prior／中度 | 0/20 | 0/50 | 0／0（共 15） | 120.1 mm | 21.53° | 316.7 mm | 5/20 | 0.00 s |
| 扰动监督 Best／无扰动 | 0/20 | 0/50 | 0／0（共 15） | 124.5 mm | 3.02° | 152.0 mm | — | — |
| 扰动监督 Best／轻度 | 1/20 | 1/50 | 0／0（共 15） | 117.1 mm | 3.07° | 154.1 mm | 20/20 | 0.00 s |
| 扰动监督 Best／中度 | 0/20 | 0/50 | 0／0（共 15） | 118.6 mm | 3.44° | 142.5 mm | 20/20 | 0.00 s |
| DAgger Best／无扰动 | 1/20 | 2/50 | 0／0（共 15） | 55.1 mm | 7.87° | 96.7 mm | — | — |
| DAgger Best／轻度 | 0/20 | 0/50 | 0／0（共 15） | 54.6 mm | 8.15° | 99.2 mm | 20/20 | 0.00 s |
| DAgger Best／中度 | 2/20 | 4/50 | 0／0（共 15） | 49.9 mm | 7.96° | 91.5 mm | 21/22 | 0.11 s |
| DAgger Final／无扰动 | 1/20 | 2/50 | 0／0（共 15） | 55.1 mm | 7.87° | 96.7 mm | — | — |
| DAgger Final／轻度 | 0/20 | 0/50 | 0／0（共 15） | 54.6 mm | 8.15° | 99.2 mm | 20/20 | 0.00 s |
| DAgger Final／中度 | 2/20 | 4/50 | 0／0（共 15） | 49.9 mm | 7.96° | 91.5 mm | 21/22 | 0.11 s |

跟踪误差为各回合有效执行段 RMSE 的均值，失败提前终止会缩短统计区间。扰动的最大偏差、达到恢复标准但从未超出误差带的计数、逐球抓取抬升与投放、以及每场终止原因均在原始结果内。

[完整评测汇总](results/m1_cvae_student_adaptive/assessment.json) · [逐场闭环结果](results/m1_cvae_student_adaptive/per_scene.json)

## Checkpoint 和回放

- 监督 Best `logs/m1_multiball/cvae_student_adaptive_20261228_162612/adapt/best.pt`
- 监督 Final `logs/m1_multiball/cvae_student_adaptive_20261228_162612/adapt/final.pt`
- 在线 Best `logs/m1_multiball/cvae_student_adaptive_20261228_162612/online/checkpoint_00010817/student.pt`
- 在线 Final `logs/m1_multiball/cvae_student_adaptive_20261228_162612/online/final.pt`
- Best 完整恢复点 `logs/m1_multiball/cvae_student_adaptive_20261228_162612/online/checkpoint_00010817/state.pt`
- Final 完整恢复点 `logs/m1_multiball/cvae_student_adaptive_20261228_162612/online/checkpoint_00010817/state.pt`

- Teacher Posterior 同一场中度扰动视频 [回放](results/m1_cvae_student_adaptive/teacher_episode_730917_moderate.mp4)
- DAgger Best 同一场中度扰动视频 [回放](results/m1_cvae_student_adaptive/dagger_best_episode_730917_moderate.mp4)

## 执行、评测及恢复命令

以下命令从仓库根目录执行。恢复时使用新的输出目录，累计时间由 `--max-minutes` 指定。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
out=logs/m1_multiball/cvae_student_adaptive_20261228_162612
src=logs/m1_multiball/cvae_teacher_transfer_20261228_104101
common=(--controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
  --clean "$src/catalog" --teacher "$src/rl/best/teacher.pt")
"$py" -u scripts/m1_student_dagger.py pool "${common[@]}" --per-count 32 --envs 64 \
  --alignment-stride 8 --adaptive-assets --output "$out/normal"
"$py" -u scripts/m1_student_dagger.py disturb "${common[@]}" --per-count 32 --envs 64 \
  --disturbance-jobs 900 --normal "$out/normal" --output "$out/disturbed"
"$py" -u scripts/m1_student_dagger.py adapt "${common[@]}" --per-count 32 --batch 2048 \
  --normal "$out/normal" --disturbed "$out/disturbed" --lr 0.0001 --max-minutes 30 \
  --output "$out/adapt"
online=("${common[@]}" --per-count 32 --pool "$out/normal" --adaptive-normal "$out/normal/alignment"
  --adaptive-disturbed "$out/disturbed" --batch 2048 --lr 0.0001 --collect-steps 8 --updates 4
  --replay-capacity 131072 --recent-fraction 0.5 --teacher-probability 0.2 --teacher-decay-steps 25000000
  --eval-every-minutes 30 --checkpoint-every-minutes 30 --no-online-pool --envs 1024 --dev-per-count 5)
"$py" -u scripts/m1_student_dagger.py train "${online[@]}" --max-minutes 180 \
  --warm-start "$out/adapt/best.pt" --output "$out/online"
"$py" -u scripts/m1_student_dagger.py assess "${common[@]}" --batch 10 --videos \
  --student "adapted=$out/adapt/best.pt" --student "dagger_best=$out/online/checkpoint_00010817/student.pt" \
  --student "dagger_final=$out/online/final.pt" --output "$out/assessment"
# 从 180 分钟前的完整 checkpoint 恢复时
# "$py" -u scripts/m1_student_dagger.py train "${online[@]}" --max-minutes 180 \
#   --resume "$out/online/<checkpoint>" --output "$out/online_resumed"
ffplay "logs/m1_multiball/cvae_student_adaptive_20261228_162612/assessment/teacher/replay_moderate/teacher_episode_730917_moderate.mp4"
ffplay "logs/m1_multiball/cvae_student_adaptive_20261228_162612/assessment/dagger_best/replay_moderate/dagger_best_episode_730917_moderate.mp4"
```

## 结论

正常条件下，完整任务从原始 Prior 的 0/20，经扰动监督达到 0/20，再到在线 Best 的 1/20。中度扰动下在线 Best 投放 4/50，第二球投放 0/15。训练内评估以单批 20 场运行，最终评估以每批 10 场运行。两者的逐场放置结果有差异，均保留原始记录。Teacher 的轻中度扰动均达到误差带标准，35 次暴露均未越出误差带。这两档扰动对 Teacher 的恢复能力区分有限。

## 730481 持球转向的同状态接管

单环境出生回放复现了 730481 的 1,143 步终止。首段转向在第 72–211 帧，空爪、正向旋转。第 597 帧辅助抓取、第 611 帧抬升。第二段可见转向在第 925 帧进入明显角速度区间，机器人仍持首球，正在转向篮筐。两段平移速度指令均为零，平均角速度指令分别约为 +0.33 和 −0.34 rad/s。

第一段的首个参考对角支撑在第 74 帧，Student 在第 73 帧已经建立对应支撑。第二段的首个参考对角支撑在第 914 帧，Teacher 在第 916 帧建立支撑，Student 仍四轮接地。Student 在第 927 帧短暂进入相反的对角组。之后，Student 的四轮接地率从首段的 34% 增至 87%，对角支撑率从 56% 降至 8%，接地轮侧滑 RMS 从 23 增至 65 mm/s。相同参考帧内，Teacher 的持球转向对角支撑率为 65%，侧滑 RMS 为 21 mm/s。Student 的航向 RMSE 从 2.9° 增至 19.2°，终止前达到 46.9°。同一实际状态上，两个转向窗的 latent MSE 依次为 0.248 和 0.168。全窗 latent 均值难以反映起步换脚和后续支撑时序的偏差。

所有分支使用相同物理快照、参考时钟、夹爪和 Action Decoder。持续切到 Teacher Posterior 时，每个控制步按分支的实际物理状态重算 latent。730481 在转向入段或其后 0.4 秒接管均投放两球，等航向偏差达到 12° 再接管则投放零球并触发篮筐朝向等待超时。

在第 925–1266 帧单独替换动作组，然后交还 Student，第一段持球转向的对照如下。教师动作均由实际物理状态实时生成。

| 持球转向期间的控制 | 转向最大航向偏差 | 最终投放 |
| --- | ---: | ---: |
| Student | 46.9° | 0/2 |
| 仅替换轮速目标 | 47.2° | 0/2 |
| 仅替换腿部目标 | 3.1° | 1/2 |
| 替换腿、轮目标 | 3.2° | 1/2 |
| 替换腿、轮、臂目标 | 3.0° | 1/2 |

730917 在首球持球转向后也有类似的早晚接管差异。早期接管后投放 3/3，等航向偏差达到 12° 后接管为 0/3。730578 的单环境 Student 自己完成首球投放，持续早接管完成 2/2。持球转向是已验证的首球瓶颈，修复该段后，后续球间衔接仍可能失败。

现有 Student 的 Task 可表明放置模式，History 含关节和机身状态。轮足接触掩码用于诊断。Teacher 的未来参考包含腿部运动和参考相对航向，可提供换脚线索。当前实验定位了腿部支撑链路和早期干预窗口。持球、旋转方向、进入转向时的姿态与运动历史仍然相关，无法从这些分支独立判定哪项造成 Prior 的预测偏差。优先检验从持球运输进入旋转时的第一组抬腿和连续换腿，并用同一快照和后续投放作为验收。当前结果尚不足以判断需要独立 Student 强化学习。

[同状态分支与逐段原始指标](results/m1_cvae_student_adaptive/turn_730481.json) · [轮足接触时序](results/m1_cvae_student_adaptive/turn_730481_contact.png) · [航向与 TCP 曲线](results/m1_cvae_student_adaptive/turn_730481_tracking.png)

### 目标切换与纠偏采样追查

在 730481 的 Student 出生回放逐步读取实际输入，将 `Task` 的三维机身坐标反变换到世界系，再和球心及该球的规划放置点比较。第 598 帧辅助抓持已生效，仍处在确认抬升阶段。第 612 帧 `PLACE` 从 0 切为 1，目标同步从球心切至 `[0.265, -1.280, 0.340] m`。Teacher 在第 611 帧使用同一个放置点。两条回放全部校验步的目标坐标与当前 Gate 定义一致，世界坐标最大绝对误差小于 1 μm。Student 从第 612 帧到终止一直读取该放置点；第 914 帧发生漏抬腿时，目标已切换约 6 秒。同一回放上，训练输入构造和评估构造的当前 Command 逐元素一致。 [目标切换代码](../src/supermimic/sugarv2/dynamic_reference.py#L711) · [Task 和 Command 构造](../src/supermimic/sugarv2/command_latent.py#L231)

在第 904–924 帧，Student 在线训练后在自己的实际状态上的腿部目标 RMSE 为 0.133 rad，首次空爪转向相近窗口第 64–84 帧为 0.060 rad。把相同持球参考帧放到 Teacher 的实际回放状态上，误差为 0.0075 rad。扰动监督 Best 在 Student 的实际状态上也有 0.121 rad 的误差。在第 904–975 帧连续 72 步中，没有一步超过在线优先采样的 XY、yaw、TCP 跟踪阈值。当前优先规则会在支撑切换失配累积为底盘或 TCP 偏差后才提高抽样概率。 [在线优先采样](../src/supermimic/sugarv2/student_dagger.py#L352)

按持球参考段的第一组计划对角支撑前后 10 帧统计，正常专家池有 806 条起步样本，扰动专家池有 248 条。最终在线环中的 1,516 条持球转向起步样本只有 21 条属于高偏离优先集合。以最终环和最后一个采集块计算，每个 2,048 条混合 batch 预计抽到约 395 条持球旋转样本，其中约 14 条落在这个启动窗口。持球稳态旋转已有覆盖，启动时相和抬腿失配暂未被单独调度。这个采样缺口已量化，改变窗口采样能否改善闭环仍需要配对实验。

[逐帧目标、动作误差和最后采样窗口统计](results/m1_cvae_student_adaptive/target_handoff_730481.json)
