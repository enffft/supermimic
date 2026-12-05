# M1 多任务 SuperMimic 教师后训练

启动脚本默认运行 300 分钟有效训练，随后自动评估最佳和末次权重。训练时间计入采样与参数更新，周期验证和最后评测另计。严格加载历史单球教师 #1049 的全部参数，保留 23 维动作和原状态、未来参考归一化。电机目标包络覆盖原教师及十类新参考的并集，新建多任务世界模型、GAE critic 和优化器。

训练拟合真实 UniLab CPU 轨迹，在 GPU 上执行 12 步可微想象优化 Actor。世界模型预热 12 次更新。模型显式接收任务类别、当前铰链／滑轨行程及物体跟随状态。切换当前目标时截断涉及该切换的世界模型滚动。

## 1024 个环境

| 任务 | 环境 | 助力条件 |
|---|---:|---|
| 开门 | 192 | 稳定双指抓住把手 |
| 拉抽屉 | 160 | 稳定双指抓住把手 |
| 地面到桌面 | 128 | 稳定双指且真实离地 |
| 桌间转移 | 96 | 稳定双指且离开原支撑 |
| 桌面到地面 | 80 | 稳定双指且离开原支撑 |
| 瓶子扶正 | 96 | 稳定双指且离开原支撑 |
| 混合物体收集 | 96 | 分别检查各物体真实抬升 |
| 散布四球收集 | 64 | 分别检查各球真实抬升 |
| 推方块 | 56 | 被动接触 |
| 双按钮 | 56 | 被动接触 |

球和自由物体需抬升至少 28 mm。球、物体和把手都要求连续 12 帧的双指压紧、对中及低相对滑速，才为相应环境接合 MuJoCo 位置约束。单指目标超过开爪门槛时释放，同一物体在本回合不会重新接合。轨迹归档中的物体位姿用于参考，物体和家具由 MuJoCo 自由体、滑轨或铰链积分。

训练使用 AMP 的 natural_20261130，每类一个固定几何模板。加入小范围底盘起始位姿扰动，并从首次接触前采样 RSI。完整起点评估包括全部多物体操作。最终评测优先读 Seed 43/44 的已有几何变体，对没有变体的任务用确定性起点扰动，结果显式标为 reset_offset。已见训练场景的完整起点验证用于选 best，几何变体留到最后的配对评估。

## 正式启动

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
run="$PWD/logs/m1_interaction_supermimic/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname "$run")"
nohup bash scripts/run_m1_interaction_supermimic.sh "$run" > "$run.console.log" 2>&1 &
printf 'PID %s\nRun %s\nConsole %s\n' "$!" "$run" "$run.console.log"
~~~

- **run.json** 记录分配、参考来源、评估名单、运行状态与有效训练秒数。
- **progress.jsonl** 记录真实控制步、各任务抓持与助力帧、世界模型误差和想象梯度。
- **teacher_best.pt 和 teacher_latest.pt** 保存教师、critic、世界模型和优化器。
- **evaluation_best_assist_on.json、evaluation_best_assist_off.json 及对应 latest 文件** 保存同场景、同起点的配对评估。
- **evaluation_summary.json** 汇总最佳与末次。终止时若只有本轮不完整评估，查看 run.json 状态和各评估文件。

所有运行写入新目录。通过 TRAIN_MINUTES 修改训练时长。每 30 分钟做一次完整起点确定性验证。

## 2026-12-05 续训与评测

第一轮在第 2036 次更新后中断，保存的末次权重为 #2030。系统日志中的 MuJoCo 3.11.0 崩溃地址对应 `projectOriginPlane`，与上游 Native CCD 的 EPA 边界错误吻合。多任务场景在 MuJoCo 3.11.x 下启用 libccd。采样仍经 UniLab/UniSim 的 `mjbatch.Batch` 批量运行，模型在 `cuda:0` 更新。 [MuJoCo #3646](https://github.com/google-deepmind/mujoco/issues/3646)

通过 `RESUME_CHECKPOINT` 指向第一轮的 `teacher_latest.pt`，并用 `TRAIN_MINUTES=150` 启动续训。恢复教师、Critic、世界模型和优化器，从新采样开始填充回放缓冲区。续训开启抓后跟随辅助，在原 1024 个环境上完成 117,637,120 个新增控制步。最终评测于北京时间 11:33 完成。

在同一批 19 个完整起点场景上，用确定性动作配对测试开关辅助。完整场景通过要求该场景的全部单项目标通过，共 29 个单项目标。

| 权重 | 辅助 | 完整场景 | 单项目标 | 散布球入框 | 摔倒场景 |
|---|---|---:|---:|---:|---:|
| 最佳 #2747 | 开 | 2/19 | 8/29 | 4/8 | 0/19 |
| 最佳 #2747 | 关 | 2/19 | 4/29 | 0/8 | 0/19 |
| 末次 #3825 | 开 | 2/19 | 4/29 | 0/8 | 2/19 |
| 末次 #3825 | 关 | 2/19 | 4/29 | 0/8 | 0/19 |

四组评测完整通过的均为两个双按钮场景。#2747 开辅助时，两组四球场景各有两颗球入框。#3825 开辅助时这两个场景均摔倒。TCP 轨迹 RMSE 的跨场景中位数从 #2747 的 0.95 cm 降到 #3825 的 0.80 cm。

#2747 开辅助时，两组抽屉均达到目标行程，目标约为 19.6 cm 和 22.3 cm。释放后的最终行程分别为 9.3 cm 和 11.9 cm，低于最终行程至少为目标 90% 的门槛。开门场景均未形成稳定抓持，辅助未接合。 [汇总与逐场数据](results/m1_interaction_teacher_20261205/)

## 实时 Play

在本机 `go2_unilab` 环境和仓库根目录运行以下命令。脚本从 checkpoint 所在目录加载评测场景，以完整起点实时运行 MuJoCo。

~~~bash
PYTHONPATH="$PWD/src:$HOME/AMP-LOCO-M1" python scripts/play_m1_interaction.py \
  logs/m1_interaction_supermimic/resume_libccd_20261205_085443/teacher_best.pt \
  --task ball_collection --scenario reset_offset_1 --assist
~~~

可用 `--task drawer_open --scenario variant_43` 查看抽屉，用 `--no-assist` 查看关闭辅助的表现。
