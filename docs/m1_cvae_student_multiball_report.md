# M1 CVAE Student 多球阶段报告

[持球旋转专项诊断，包括 A–D 姿态对照、逐帧腿目标和条件近邻](m1_cvae_student_rotation_diagnosis.md)

截至 2026-12-28，Student 已完成 30 分钟扰动专家监督、90 分钟自适应 DAgger，以及从完整存档继续的 30 分钟转向窗口优先采样。最终版本在无扰动、轻度和中度三组验证中均完成 **4/20 场**，成功场景是同样四个单球布局。三个条件下均抓取并抬升首球 **20/20**。15 个多球布局均在首球投放前终止，第二球捕获和投放均为 **0/15**。以下数字以最终统一评测为准。 [90 分钟阶段](m1_cvae_student_adaptive_dagger.md) · [额外 30 分钟对照](m1_cvae_student_turn_entry.md)

## 训练与评测合同

沿用 1000 条因果对角步态 Motion Bank 及原 960／20／20 布局划分。按球数分层抽取 128 个训练布局，固定验证集包含 1–4 球各 5 场、共 50 次投放目标。Teacher 使用迁移实验 90 分钟 Best 权重。Student 从同一 Teacher 的 Conditional Prior 初始化，输入为 790D History、Task 和 Command，输出 64D 确定性 latent。两者共享冻结 Action Decoder。训练仅更新 Student Prior，目标为腿、轮、臂归一化分组动作误差，加上 0.1 倍 latent MSE。最终评测从任务起点运行，采用同一参考夹爪、辅助抓持与时钟合同，使用仿真任务接口和参考命令。 [Teacher 迁移验证](m1_cvae_teacher_transfer_results.md) · [训练代码](../src/supermimic/sugarv2/student_dagger_train.py)

| 阶段 | 实际数据或预算 | 主要变更 |
| --- | --- | --- |
| 专家采集 | 正常标签 82,653 条，扰动标签 71,054 条，物理 RSI 快照 15,773 个 | 冻结 Teacher 在 MuJoCo 中采样。轻、中度各 896/900 个扰动起点符合准入标准 |
| 扰动监督 | 30.00 分钟，234,943 次更新 | 正常和扰动专家各占一半 |
| 自适应 DAgger | 90.02 分钟，43,268 次更新，88,612,864 条有效转移 | 1,024 环境，三池采样 614／410／1,024，物理 RSI 按失败窗口调整，Teacher 接管预算逐步退至零 |
| 转向窗口续训 | 额外 30.02 分钟，13,400 次更新，27,443,200 条有效转移 | 从 `checkpoint_00010817` 完整恢复。各池预留 10% 转向起步样本，实际平均每批命中约 218 条。在线 Teacher 执行零步 |

训练时的 20 场开发评估使用单批，发布结果以每批 10 场的固定评测为准。两种批大小下的个别投放结果有差异，均保留原始记录。 [90 分钟训练记录](results/m1_cvae_student_adaptive/training.json) · [续训记录](results/m1_cvae_student_turn_entry/training.json)

## 固定 20 场结果

每格依次为完整任务成功和总投放。90 与 120 分钟 Student 的第二球捕获及投放在所有条件下均为 0/15。

| 策略 | 无扰动 | 轻度扰动 | 中度扰动 |
| --- | ---: | ---: | ---: |
| Teacher Posterior | 20/20，50/50 | 20/20，50/50 | 20/20，50/50 |
| 初始化 Conditional Prior | 0/20，0/50 | 0/20，0/50 | 0/20，0/50 |
| 扰动监督 Best | 0/20，0/50 | 1/20，1/50 | 0/20，0/50 |
| 90 分钟 DAgger | 1/20，2/50 | 0/20，0/50 | 2/20，4/50 |
| 120 分钟 Student | 4/20，4/50 | 4/20，4/50 | 4/20，4/50 |

90→120 分钟，正常组首球捕获从 11/20 提到 20/20，XY RMSE 从 55.1 mm 降至 24.1 mm，TCP RMSE 从 96.7 mm 降至 57.7 mm。三种条件下的四个成功布局均为 `730733`、`730503`、`730263`、`730643`。Teacher 在轻、中度各 35 次扰动暴露中始终处于预设误差带内，这两档扰动的完成率主要衡量执行稳定性。跟踪误差按各回合有效执行段计算。 [90 分钟逐场](results/m1_cvae_student_adaptive/per_scene.json) · [120 分钟逐场](results/m1_cvae_student_turn_entry/per_scene.json) · [扰动暴露与恢复统计](results/m1_cvae_student_turn_entry/evaluation.json)

## 持球转向失效的证据

**放置目标已正确切换。** 在 730481，Student 第 612 帧将 `PLACE` 从 0 切到 1，Task 世界坐标同步切到放置点 `[0.265, -1.280, 0.340] m`。第 914 帧出现首组支撑失配，目标已经切换约 6 秒；此时仍在执行首球持球转向。第 904–975 帧的腿部目标已和 Teacher 有明显差异，72 帧实际状态均低于原几何误差优先采样的触发阈值。 [目标、Gate 与动作逐帧验证](results/m1_cvae_student_adaptive/target_handoff_730481.json)

**这次优先窗口只有约 0.4 秒，部分布局还偏离首摆。** 实现从明显 yaw 指令向前回看 16 帧。如果候选时刻已经处在双轮支撑内，代码回退到 yaw 触发帧作为窗口中心。730578 和 730917 都出现该回退，第一次和第二次对角支撑的起点都在加权窗口之外。730481 覆盖了第一次起点，后续换腿由普通采样覆盖。 [窗口复算和逐帧依据](results/m1_cvae_student_turn_entry/window_alignment.json) · [窗口代码](../src/supermimic/sugarv2/student_dagger_adaptive.py)

| 验证布局 | 实际优先窗口 | 最初两个参考对角支撑起点 | 窗口内起点 |
| --- | ---: | ---: | ---: |
| 730481 | 904–924 | 914、941 | 914 |
| 730578 | 984–1004 | 975、1006 | 无 |
| 730917 | 978–998 | 970、1000 | 无 |

**730481 的换腿改进集中在前两秒。** 从同一持球快照出发，前两秒参考要求对角支撑的 80 帧里，组别完全匹配的帧数由 11 增至 40；续训版在随后两秒只匹配 2 帧。第 3–4 秒实际平均 yaw 速度约为 −0.087 rad/s，参考为 −0.398 rad/s。固定专家验证的起步窗也呈现分化，轮速目标 RMSE 从 0.151 降至 0.118 rad/s，腿部从 0.00939 增至 0.00996 rad。 [同状态轨迹](results/m1_cvae_student_turn_entry/same_state.png) · [分秒支撑和转速统计](results/m1_cvae_student_turn_entry/turn_followthrough.json)

**腿部接管验证了首球瓶颈的可恢复性。** 在 730481 和 730917，从原策略的同一个持球快照开始，保留 Student 的轮速、手臂和参考夹爪，仅用 Teacher 实时计算的腿部目标，分别在转向前两秒或整段介入，两场均从零投放变为成功投首球。仅在两秒后介入只救回 730481。从 120 分钟策略自身访问的快照复核，整段接管也都救回首球。交还 Student 后，两场都没投进第二球。 [接管条件、终止原因和投放帧](results/m1_cvae_student_turn_entry/turn_followthrough.json)

窗口过短和锚点回退已由实际样本复算确认。它们各自对闭环失败的影响仍需等时长对照。待验证方案是按参考接触的实际起点对齐，覆盖约两秒的连续换腿，用同状态下的支撑组别、持续转速和首球投放作为联合验收。该方案尚未启动训练。

## 回放、存档与复现

| 资产 | 本地相对路径 |
| --- | --- |
| Teacher 策略 | `logs/m1_multiball/cvae_teacher_transfer_20261228_104101/rl/best/teacher.pt` |
| 90 分钟策略 | `logs/m1_multiball/cvae_student_adaptive_20261228_162612/online/final.pt` |
| 90 分钟完整恢复 | `logs/m1_multiball/cvae_student_adaptive_20261228_162612/online/checkpoint_00010817/state.pt` |
| 120 分钟策略 | `logs/m1_multiball/cvae_student_turn_entry_20261228_192440/train/final.pt` |
| 120 分钟完整恢复 | `logs/m1_multiball/cvae_student_turn_entry_20261228_192440/train/checkpoint_00014167/state.pt` |

120 分钟的 Best 与 Final 策略由同一更新点导出。上述模型及完整恢复状态保存在实验主机。GitHub 包含代码、报告、结构化评测、曲线和回放。 [资产 SHA-256 与大小](results/m1_cvae_student_turn_entry/checkpoint_manifest.json)

- 730917 中度扰动，90 分钟实验的 [Teacher](results/m1_cvae_student_adaptive/teacher_episode_730917_moderate.mp4) 与 [Student](results/m1_cvae_student_adaptive/dagger_best_episode_730917_moderate.mp4)。
- 730200 中度扰动，120 分钟实验的 [Teacher](results/m1_cvae_student_turn_entry/teacher_episode_730200_moderate.mp4) 与 [Student](results/m1_cvae_student_turn_entry/turn_final_episode_730200_moderate.mp4)。
- 训练、恢复和评测命令见 [90 分钟阶段](m1_cvae_student_adaptive_dagger.md#执行评测及恢复命令) 和 [30 分钟续训](m1_cvae_student_turn_entry.md#复现)。

在实验主机仓库根目录执行以下命令，可以回放 730481 的 120 分钟 Student。替换 checkpoint 为表中的 90 分钟策略即可对照。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
MUJOCO_GL=glfw /home/yifeiy/miniconda3/envs/go2_unilab/bin/python \
  scripts/m1_student_dagger.py play \
  --controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt \
  --clean logs/m1_multiball/cvae_teacher_transfer_20261228_104101/catalog \
  --checkpoint logs/m1_multiball/cvae_student_turn_entry_20261228_192440/train/final.pt \
  --split validation --episode-id 730481 --oracle-gripper
```
