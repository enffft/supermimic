# M1 CVAE Student 首球投放后第三次旋转失配审计

2026-12-29。本轮针对最新两小时续训 Final Student，审计首球投放后的下一次导航旋转。主场景为 730481，并加入失败场景 730578 和成功场景 730744 做对照。分析使用 Final Student 的真实 MuJoCo rollout，Teacher 20/20 的结果作为任务上限参考。逐帧数据和汇总统计保存在 [专项结果目录](results/m1_cvae_student_post_release_rotation/summary.json)。

## 结论

730481 的问题发生在第二个球的第一次转向，也就是整条多球轨迹中的第三次显著旋转。首球已经完成投放，任务目标也已经切换。Student 收到的旋转 Command 正常增加到约 0.40 rad/s，第三次旋转开始时航向误差只有 0.39°。此时 Student 没有生成足够的摆腿目标，实际四轮接地，随后机身高度下降、姿态倾斜并进入扭曲状态。

- **已验证。** 目标球切换成功。730481 在控制帧 1933 从 Task 0 切到 Task 1，首球放置事件出现在控制帧 1801，任务切换事件出现在控制帧 1932。
- **已验证。** 旋转 Command 和参考时钟没有提前置零、方向反转或突变。Task 1 切换后，ωz 从 0 平滑增加，第三次显著旋转从控制帧 2076 开始。
- **已验证。** 失效首先出现在运动目标预测和接触时序。第三次旋转起点的膝目标与参考 RMSE 已为 0.086 rad，控制帧 2094 超过 0.10 rad，控制帧 2151 超过 0.30 rad。大航向误差随后才出现。
- **已验证。** 730481 第三次旋转的 2076–2282 帧中，实际四轮接地比例为 99.5%，实际对角支撑比例为 0%，参考对角支撑比例为 76.3%。Yaw 速度 RMSE 为 0.247 rad/s，机身高度最低降到 0.383 m，终止时姿态误差为 0.892 rad。
- **已验证。** 这不是所有首球投放后旋转都会失败。730744 在相同 Final Student 下完成两球任务。其第三次旋转实际对角支撑比例为 51.8%，四轮接地比例为 36.4%，Yaw 速度 RMSE 为 0.066 rad/s，机身高度最低为 0.425 m。
- **技术推测。** 主要问题是 Conditional Prior 在一部分“首球投放后、目标球已切换、持球状态刚解除、History 仍带有篮筐撤离运动”的条件上产生了错误的连续步态目标。当前数据可以确认这个条件区域存在失配，尚不能把问题归结为单独的目标球位置、旋转方向或 History 长度。

## 复核的执行合同

本轮没有修改网络、输入、Action Decoder、PD、辅助抓取协议或参考时钟。730481 的关键帧如下。

| 控制帧 | 任务状态 | 事件 | ωz Command | 航向误差 | 四轮接地 | 说明 |
|---:|---:|---|---:|---:|---|---|
| 1801 | Task 0 | 首球放置 | 0.000 | 约 1.4° | 是 | 首球投放事件 |
| 1932 | Task 0 | 任务切换 | 0.000 | 约 1.3° | 是 | Gate 触发切换 |
| 1933 | Task 1 | 新目标生效 | 0.000 | 约 1.3° | 是 | Task 从 0 变为 1 |
| 2076 | Task 1 | 第三次旋转开始 | 0.201 | 0.39° | 是 | 参考开始要求对角摆腿 |
| 2094 | Task 1 | 腿目标失配扩大 | 约 0.236 | 约 2.4° | 是 | 膝目标 RMSE 超过 0.10 rad |
| 2151 | Task 1 | 扭曲姿态形成 | 约 0.331 | 约 8.3° | 是 | 膝目标 RMSE 超过 0.30 rad |
| 2282 | Task 1 | 严重跟踪终止 | 0.389 | 51.1° | 是 | 机身高度约 0.383 m |

Task 1 切换时，网络的目标状态输入发生了预期变化，Command 的 TCP 部分保持合法。该 rollout 没有动作投影、输入裁剪或动作饱和记录。命令、目标和执行合同没有提供训练框架切换失败的证据。逐帧 CSV 保存在 [730481 原始诊断表](results/m1_cvae_student_post_release_rotation/730481.csv)。

## 同一条 730481 轨迹的三次旋转

| 旋转 | 控制帧 | 任务 | 四轮接地比例 | 实际对角支撑比例 | 参考对角支撑比例 | Yaw 速度 RMSE | 膝目标 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第一次 | 72–211 | 0 | 41.4% | 41.4% | 78.6% | 0.060 | 0.135 |
| 第二次 | 925–1266 | 0 | 33.6% | 51.8% | 76.0% | 0.061 | 0.194 |
| 第三次 | 2076–2282 | 1 | 99.5% | 0% | 76.3% | 0.247 | 0.349 |

前两次旋转仍然存在参考接触时序偏差，但底盘能够完成首球接近、抬升和投放。第三次旋转的异常程度明显不同，表现为从旋转起步开始持续四轮接地，之后腿部目标逐渐不对称。完整时序图见 [730481 放大曲线](results/m1_cvae_student_post_release_rotation/730481_post_release_zoom.png)。

## 失败与成功布局对照

| 布局 | 首球投放 | 第三次旋转对角支撑率 | 四轮接地率 | Yaw 速度 RMSE | 膝目标 RMSE | 最低机身高度 | 结果 |
|---|---|---:|---:|---:|---:|---:|---|
| 730481 | 是 | 0% | 99.5% | 0.247 | 0.349 | 0.383 m | 严重跟踪终止 |
| 730578 | 是 | 0% | 96.9% | 0.213 | 0.358 | 0.380 m | 严重跟踪终止 |
| 730744 | 是 | 51.8% | 36.4% | 0.066 | 0.207 | 0.425 m | 两球完成 |

730744 的成功说明“首球投放后必须失败”不成立。失败与成功场景的 Task、Command、目标球几何和历史状态同时不同。730481 的 Task 条件在第三次旋转起点约为 [-1.56, 1.29, -0.40, 0]，730744 约为 [-0.03, -2.28, -0.40, 0]。这表明新目标的相对几何可能改变了 Prior 的条件映射，但这组数据还没有分离目标几何与实际机身状态的因果作用。三场逐帧统计见 [专项汇总](results/m1_cvae_student_post_release_rotation/summary.json)。

固定 20 场 Final Student 评测中，完整任务为 7/20，首球抓取为 19/20，首球投放为 18/20，第二球抓取为 4/15，第二球投放为 3/15，总投放为 23/50。Teacher 在相同验证合同下为 20/20、50/50。首球阶段的成功率和首球之后的第二目标成功率之间存在明显落差，和 730481 的逐帧定位一致。 [固定评测原始结果](results/m1_cvae_student_post_release_rotation/fixed_evaluation.json)

## 扭曲姿态的形成过程

730481 第三次旋转起点的膝目标仍接近参考。到控制帧 2151，Student 的四个膝目标约为 [-1.54, -1.92, 1.95, 1.54]，参考约为 [-1.94, -1.79, 1.79, 1.94]。到控制帧 2282，Student 约为 [-1.22, -2.00, 1.92, 1.35]，参考约为 [-1.89, -1.91, 1.91, 1.89]。两侧腿目标逐渐出现相反方向的非对称误差，四个轮子又持续接触地面，最终造成机身滚转和俯仰同时增大。

因此视频中的扭曲姿态是腿部目标失配和接触时序失配累积后的物理结果。当前证据不支持把它解释成篮筐碰撞、夹爪掉球、PD 饱和或任务目标没有切换。730481 的同步回放见 [Final Student 回放](results/m1_cvae_student_post_release_rotation/replay/student_final_730481_post_release.mp4)。

## 与前序实验的关系

此前同状态 Teacher 接管实验已经证明，在部分 Student 真实访问状态上，仅替换运动 Teacher latent 就能重新建立对角步态并完成首球投放。此前实验也确认，Student 和 Teacher 共享 Action Decoder，且命令输入、PD 和物理执行合同一致。当前专项结果进一步把失效定位到首球投放后的目标切换条件和第三次旋转的 Prior 输出时序。 [前序持球旋转诊断](m1_cvae_student_rotation_diagnosis.md) · [前序纠偏续训结果](m1_cvae_student_rotation_recovery.md)

## 后续验证建议

下一步应先做受控对照，避免继续扩大混合数据训练预算。

1. 固定 730481 的首球投放后真实快照，分别只替换目标球几何、只替换 Task 条件、只替换 History 和上一动作，逐项观察第三次旋转的腿目标和接触时序。
2. 在同一真实快照上实时计算 Teacher latent、Student latent、Teacher 腿目标和 Student 腿目标，确认 Teacher 是否仍能在该精确状态建立两次以上交替。
3. 对所有固定 20 场提取首球放置后第三次旋转的前 0.5 秒窗口，按目标相对方向、持球状态、撤离姿态和旋转方向分桶统计。训练采样应优先补齐失败桶，同时保留成功桶作为反例。
4. 单独验证 Task 切换时 10 帧 History 是否携带了篮筐撤离阶段的速度和腿部状态，避免把“目标切换后的条件歧义”和“History 太短”混为一个结论。

## 复现命令

以下命令重新保存 730481 的逐帧 Final Student rollout，并生成本报告使用的统计。参考路径从评测结果中解析，命令适用于当前实验主机。

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
base=logs/m1_multiball/cvae_student_gait_recovery_20261229_000000
run="$base/post_release_audit_repro"
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python

"$py" -u scripts/m1_student_dagger.py evaluate \
  --controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt \
  --clean logs/m1_multiball/cvae_teacher_transfer_20261228_104101/catalog \
  --checkpoint "$base/train/final.pt" \
  --split validation --episode-id 730481 --steps 11100 --batch 1 \
  --traces --output "$run/730481"

ref=$(python - "$base/evaluation_final/gait_final/normal/results.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
print(next(row["path"] for row in rows if row["episode_id"] == 730481) + "/episode.npz")
PY
)

"$py" scripts/audit_m1_student_post_release_rotation.py \
  --trace "730481=$run/730481/730481.npz" \
  --reference "730481=$ref" \
  --output "$run/summary"
~~~

本轮只增加了独立审计脚本和报告结果，没有修改网络结构、训练损失或部署输入。
