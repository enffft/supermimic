# Go2 Push Elevator · Teacher 策略评估

本次实测的两个 Teacher checkpoint 都能在平地维持低姿态支撑，但尚未形成可用的速度跟踪步态。最新混合策略在 30° 操作场景中也尚未建立搭墙支撑。

## 运行与评估口径

训练代码提交为 `8bb02368cc13851b23e346dff733af8f667706ca`，使用 3072 个 mjwarp 环境。该次运行明确使用 150 分钟预训练和 400 分钟总预算，随后手动停止。权重保留在本机的 `logs/push_elevator_teacher/`。

| Checkpoint | 本阶段 PPO 更新 | 本阶段用时 | Transitions |
| --- | ---: | ---: | ---: |
| Stage 1 · `loco/latest.pt` | 1923 | 150.0 分钟 | 189,038,592 |
| Stage 2 · `button/latest.pt` | 67 | 10.1 分钟 | 6,586,368 |

使用 CPU MuJoCo 和确定性 Actor 均值进行闭环回放。对两份权重各运行 10 个相同平地固定指令，每个指令评估 5 秒。另用原生关节位置控制的零动作作为对照，记录机体系有符号速度、世界系位移、足端接触与动作饱和。平地复测覆盖 5 ms 和 2 ms 物理步长，控制频率均为 50 Hz。[运行记录](../results/push_elevator_teacher_review/run_status.json) · [Stage 1 固定指令](../results/push_elevator_teacher_review/loco_fixed.json) · [Stage 2 固定指令](../results/push_elevator_teacher_review/button_fixed.json) · [有符号速度与对照](../results/push_elevator_teacher_review/walking_signed.json)

## 平地行走表现

| 指令 | Stage 1 实际均速 | Stage 2 实际均速 |
| --- | ---: | ---: |
| 前进 +0.50 m/s | +0.035 m/s | +0.036 m/s |
| 后退 −0.30 m/s | −0.020 m/s | −0.016 m/s |
| 左移 +0.25 m/s | +0.005 m/s | +0.003 m/s |
| 右移 −0.25 m/s | −0.016 m/s | −0.016 m/s |
| 正向旋转 +0.50 rad/s | +0.043 rad/s | +0.048 rad/s |
| 反向旋转 −0.50 rad/s | −0.039 rad/s | −0.083 rad/s |

在 +0.50 m/s 指令下，两版的 XY 速度 RMSE 都为约 0.492 m/s，5 秒内分别沿世界 X 轴前进 0.183 和 0.186 m。Stage 2 把物理步长改为 2 ms 后，前进均速仍为 0.036 m/s。两版在回放最后 2 秒都把机身维持在约 0.22 m，两只前足和右后足持续着地，左后足持续离地。零动作对照在相同测试时段以四足着地，机身高度约 0.283 m。[并排回放视频](../results/push_elevator_teacher_review/forward_05_compare.mp4) · [姿态与接触记录](../results/push_elevator_teacher_review/posture.json)

Stage 2 确定性回放的前进动作中，88.6% 的关节动作分量绝对值达到 0.98。在同一物理观测上只把前进指令 +0.50 m/s 改成后退 −0.30 m/s，Stage 2 的平均绝对动作变化为 0.004。训练日志记录的是带高斯采样的执行动作，最后一轮的饱和率为 45.8%，与上述确定性回放采用不同口径。足端力输入缩小到原来的十分之一，在同一观测诊断里只使 Stage 2 饱和率从约 91% 降到约 88%，这项测试不足以把失效归因于足端力尺度。[观测探针](../results/push_elevator_teacher_review/behavior_probe.json)

## 操作表现

在 30°、按钮沿面距离 1.00 m 的 CPU 回放中，Stage 2 从正常四足初始化的 16 个环境全部触发跌倒终止，平均 0.16 s。没有建立搭墙支撑，按钮位移为 0。Stage 1 权重直接切到相同 Mani 观测和动作映射也在约 0.18 s 终止。相同初始条件下的零动作对照，16/16 个环境都维持了完整的 2.5 s 对照窗口。训练停止时，30° 课程累计结算了 240,381 个非预搭墙回合，搭墙成功率、按压成功率和晋级次数均为 0。[30° 固定回放](../results/push_elevator_teacher_review/button_30deg.json) · [操作对照](../results/push_elevator_teacher_review/behavior_probe.json)

## 是不是训练时间太短

Stage 2 的 67 次更新只能说明混合训练早期的表现，约 10 分钟不足以判断这个任务最终能否学会。与此同时，行走停滞在 Stage 1 就已出现。该阶段前 20 次到最后 20 次更新，前进 RMSE 的窗口均值仅从 0.522 降到 0.505 m/s，yaw RMSE 从 0.627 升到 0.773 rad/s，平均回合长度却从约 311 步升到上限 500 步。这与固定回放中观察到的低姿态持续支撑一致。

这次只有一个训练种子和一次手动停训，无法估计继续训练或换种子后的结果。现有结果支持把平地速度跟踪、动作饱和和 Mani 切换后立即失去支撑作为独立验收项。单纯延长这份混合 checkpoint 的预算，依据仍然不足。[TensorBoard 分段统计](../results/push_elevator_teacher_review/training_trend.json)

## 复现固定指令评估

从仓库根目录运行以下命令，使用本地保留的 checkpoint。该命令只执行推理和物理回放。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=2
for phase in loco button; do
  conda run --no-capture-output -n go2_unilab \
    python -m supermimic.push_elevator.unilab eval \
    "logs/push_elevator_teacher/$phase/latest.pt" \
    --backend mujoco --phase loco --envs 4 --seconds 5 \
    --output "logs/push_elevator_teacher_review/${phase}_fixed_replay.json"
done
```
