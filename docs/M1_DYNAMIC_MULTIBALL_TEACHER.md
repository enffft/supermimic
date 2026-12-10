# CoMotive M1 多球随机参考与 2048 环境 Teacher

基线提交 `d4fb08f975e94b23b45bdf1011101b0b7e7d6350`。训练环境为 Conda `go2_unilab`，UniLab/UniSim 原生 CPU MuJoCo 3.11.0 负责物理，RTX 4070 SUPER 12 GiB 负责 Torch 2.11.0+cu126 学习，主机 i5-14600KF、15.4 GiB RAM。之前九个生成 Worker 并发时主机出现严重内存和交换压力，本轮用已落盘参考起训，在线限制为两个 Worker，设在 CPU 18、19，物理使用 0、2、4、6、8、10、12–17。 [单球报告](M1_DYNAMIC_MOTION_BANK_TEACHER.md)

## 参考与物理接口

- 1–4 球均走原 `plan_reference("episode")`、`random_pick_and_place`、接触规划、全身 IK、解析动力学筛查和完整几何审核。单球使用中心投放。多球从上一轮验收的四球布局保留第一个接近点，抽取其余点，每个球独立加 ±0.09 m XY 扰动，机器人加 ±0.18 m XY 和 ±0.18 rad 朝向扰动，场景绕固定篮框加 ±0.18 rad，并以 0.5 概率镜像。多球最小球间距为 0.68 m、球与初始机器人距离为 1.15 m、球与篮框距离为 1.25 m。投放用原槽位及其镜像，依次剔除已使用槽位，剩余球作为规划障碍，落点和下落轨迹由原审核复查。 [配置](../experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml) · [生成器](../tools/ball_collection/dynamic_bank.py)
- 运输速度 0.49–0.56 m/s，抓取 0.090–0.108 m/s，投放 0.050–0.069 m/s。六项 arm time scale 继承上一轮单球随机范围。生成模型复用四个 mocap 球、机器人与 IK，审核仍保留全部碰撞网格，以及审核读取的真实轮胎和指垫视觉网格。其余纯显示网格只用于回放。多球生成通过原垂直抓放和带载先转向再前进设计完成，全段无重置拼接。 [基础配置](../experiments/m1_motion_generation/20261208_unified_placement_heading/unified_placement_heading.yaml)
- 每环境共用四个自由球的模型拓扑。Reset 写入有效球实际位置、机器人根与关节状态。未用球停在远离任务的无限地面上，独立间隔 1 m，初始速度为零。当前球由运动规划顺序和物理事件共同确定，Actor/World Model 只读当前球。篮框不随环境移动，目标由同一条参考的当前球真实中心或合法释放点给出。 [物理 Lane](../src/supermimic/sugarv2/dynamic_unilab.py)
- PICK→PLACE 需要真实双指接触、连续持球和实际抬升。释放后允许参考继续走完撤离，实际球在篮底支撑下稳定 12 帧、TCP 达到高度或侧向撤离条件，并走到 `retract_end` 才允许换球。换球时只更新引用进度、任务索引和门控，保留全部 MuJoCo 状态。完整任务成功另检查所有球仍在篮框中。摔倒、持球丢失、门控超时触发完整 Reset。训练 RSI 仅用首球接触前参考。
- 75D packed frame 表示保持不变，当前球的球心轨迹和名义附着位通过任务索引选择，额外保存每球初始化、投放点、真实规划事件序列及抓取顺序。未来窗口由当前 gate 截在 `safe_lift`、`retract_end` 或片段结束，跨球时不会把旧目标和新球未来混用。Reset 先采球数，后从分层库抽参考。默认四类各 25%，可在配置中调整。物理 rollout 中 Replay 持有参考 ID、帧、当前球、模式及换球 mask，换球截断 World Model 的多步学习和 imagination，GAE 只在物理 Episode 结束时清除。World Model 暂时无法显式预测其它球的碰撞，因为其状态只含当前目标球。 [共享库及门控](../src/supermimic/sugarv2/dynamic_reference.py) · [学习与 Replay](../src/supermimic/sugarv2/dynamic_train.py)
- Actor 继续接收 93D 本体和交互、4D Heading Frame 任务目标、3D 显式速度命令和 64D motion latent。参考为 6 × 42D，偏移 `[0,2,5,10,20,35]`、50 Hz、最远 0.70 s。形状保持 Encoder 252→192→128→64、Actor 164→256→192→128→23、World Model 输入 79D 物理状态加 23D 动作。所有球数共用一套权重和学习器，23D 动作中的夹爪由 Actor 输出，两个物理夹指执行同一个开度命令。
- Worker 可在 Torch rollout 期间运行，满审核后直接落盘，主进程只在 rollout 边界追加到 CPU/GPU 镜像。容量默认 500 条，尝试次数和单条超时可配置。失败任务有记录，训练继续用已存在的参考。周期性 checkpoint 默认每 25 轮，保存权重、优化器、累计步数、随机数状态、bank 引用顺序、Seed 与配置。SIGINT/SIGTERM 在当前迭代结束后保存，退出时已完成但尚未发布的参考仍可恢复。恢复包含学习状态和已完成的 bank 资产，物理批次和短期 Replay 从头初始化。

## 数据与功能验证

初始库 80 条，单球 32 条来自上一轮中心投放库，2/3/4 球各 16 条采用用户允许的链路验证规模。共 347,985 帧、约 116 分钟参考运动。评估库使用独立 Seed 911xx、912xx、913xx、914xx，各球数 5 条，20 条全部保留给评估。评估读取 checkpoint 的全部参考并检查 Seed 与实际场景哈希均不重合。

| 球数 | 初始库尝试 | 入库 | 通过率 | 合格生成均值 s | 平均参考 s | 累计帧 | 拒收原因 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 40 | 32 | 80.0% | 6.11 | 29.20 | 46,717 | 碰篮框 7、轮位超界 1 |
| 2 | 19 | 16 | 84.2% | 27.19 | 82.56 | 66,047 | 资源争用超时 2、最小间距 1 |
| 3 | 28 | 16 | 57.1% | 19.46 | 126.51 | 101,208 | 超时 8、轮位超界 3、最小间距 1 |
| 4 | 26 | 16 | 61.5% | 22.14 | 167.52 | 134,013 | 超时 2、最小间距 6、轮位超界 2 |

表中 2–4 球生产耗时包含主机内存争用阶段，在线组的数据见性能结果。80 条的 J2 峰值速度为 1.506 rad/s，峰值加速度范围为 10.174–10.247 rad/s²。128 环境核验跨 80 个参考、113 个 RSI 帧。球与根位置误差均为 0，篮框底面几何约 24 nm，TCP 约 0.55 μm，任务到世界坐标重建误差小于 1 μm，显式命令逐帧相等。对 2、3、4 球分别从受控物理状态推进篮底接触计数，三个 handoff 全部更新到正确后继球，机器人与四颗球的 qpos/qvel 在换球逻辑前后完全一致。回归测试覆盖撤离条件、篮底支撑、未来窗口和 World Model 跨目标 mask。

## 2048 环境性能

固定库和在线库均为 2048 环境、80 条相同初始参考、同一 Teacher 配置和 Seed、每轮 24 帧，分别完成 50 轮及 2,457,600 个物理控制步。在线组用两个独立 E 核 Worker。A/B 执行期间仍使用较重的生成模型，最终训练已移除纯显示网格。针对发布版本的再次 A/B 按用户要求停止。

| 指标 | 固定库 | 在线库 |
| --- | ---: | ---: |
| 物理步/s | 34,010 | 31,521 |
| 策略采样步/s | 23,213 | 21,481 |
| 整体训练步/s | 21,039 | 19,797 |
| Reset 批次均值 / P95 ms | 4.95 / 13.79 | 5.79 / 14.84 |
| 参考 Gather ms/帧 | 5.45 | 5.76 |
| Teacher Forward ms/帧 | 8.31 | 8.87 |
| World Model ms/更新 | 12.44 | 10.50 |
| 主进程平均 CPU 核数 | 7.11 | 7.15 |
| 在线生成平均 CPU 核数 | 0 | 1.74 |
| 主进程峰值 RSS MiB | 3,963 | 3,530 |
| PyTorch 峰值保留显存 MiB | 346 | 496 |
| 在线入库 / 唯一被采样新参考 | 0 / 0 | 13 / 13 |
| 新参考 Reset 命中 | 0 | 382 |

在线组训练吞吐下降 5.9%，物理步进下降 7.3%。新增 1–4 球参考分别为 3、6、2、2 条，全部进入物理采样，命中占在线组后续 Reset 的 7.9%。两 Worker 可用于本机 2048 环境。固定组比历史 2048 环境单球短测的 22,090 步/s 低约 4.8%，两次运行的参考库和碰撞拓扑不同。 [固定库摘要](../logs/m1_multiball/ab_fixed/summary.json) · [在线库摘要](../logs/m1_multiball/ab_online/summary.json)

## 有界训练和独立评估

按 2048 环境 × 24 帧 × 200 轮完成 9,830,400 个真实控制步，墙钟 447.3 s，整体 21,977 步/s。48 条在线参考入库，47 个不同 ID 被物理环境抽到，共命中 8,291 次 Reset，占后续 Reset 的 25.7%。最终库 128 条、590,737 帧，约 197 分钟参考。CPU/GPU packed frames 各分配约 224 MiB，主进程峰值 RSS 3,837 MiB，PyTorch 峰值保留显存 722 MiB。两个 Worker 在生成阶段常驻合计约 3,039 MiB，之前的较重版本合计约 5,548 MiB。两种生成模型对 1–4 球各一条代表参考的事件、关节及物体轨迹逐项比较一致，完整审核仍通过。 [训练摘要](../logs/m1_multiball/teacher_2048/summary.json) · [逐轮曲线数据](../logs/m1_multiball/teacher_2048/progress.jsonl)

| 球数 | 在线尝试 / 入库 | 合格生成均值 s | 新参考帧 | 物理步数 | 结束 Episode | 摔倒率 | 有效抓取 / 2 s 持球 / 投放 / 完整任务 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 12 / 12 | 4.80 | 16,884 | 1,844,832 | 8,257 | 41.0% | 0 / 0 / 0 / 0 |
| 2 | 9 / 8 | 12.82 | 32,444 | 2,592,799 | 7,951 | 33.8% | 0 / 0 / 0 / 0 |
| 3 | 22 / 19 | 19.60 | 118,209 | 2,668,435 | 7,982 | 33.9% | 0 / 0 / 0 / 0 |
| 4 | 18 / 9 | 26.28 | 75,215 | 2,724,334 | 8,086 | 33.9% | 0 / 0 / 0 / 0 |

在线拒收包括最小间距 6 条、轮位超工作空间 7 条，61 次尝试中无超时。按球数平均完成数和 Ball Completion Ratio 均为 0。World Model Loss 从 0.219 降至 0.0379，首尾 25 轮均值分别为 0.128 和 0.0405。真实 rollout reward 首尾 25 轮均值为 1.688 和 1.346，Actor objective loss 均值为 −6.917 和 −6.929，Critic loss 均值为 144.2 和 112.0。Encoder、显式速度命令输入列和夹爪输出行各轮梯度有限且非零。真实控制误差均值为 vx/vy/wz 0.103 m/s、0.060 m/s、0.231 rad/s，根位置/角度 0.543 m/0.595 rad，腿/臂 0.236/0.382 rad，TCP 0.848 m，夹爪 0.0302 m。当前策略仍未跨过首球真实抓取门槛。

默认每 25 轮保存，最终 [teacher.pt](../logs/m1_multiball/teacher_2048/teacher.pt) SHA-256 为 `5c83c844f3c489f0e2618c561cfeb061eff8e57b1dee67d03ca7374c33f221b2`。从最终权重另用 128 环境完成 3 轮续训，累计 9,839,616 步。接到停止测评要求时，20 条独立场景及四条代表策略回放已经运行结束，20 条均没有完成首球抓取。后续复测已停止。 [独立集记录](../logs/m1_multiball/teacher_2048/evaluation.json) · [续训摘要](../logs/m1_multiball/resume/summary.json)

## 复现命令

从仓库根运行，场景 XML 需保留导出时引用的机器人网格。输出路径应为新目录。回放加 `--viewer` 可打开交互窗口。

一轮训练先让每个环境前进 `--steps` 个控制帧，再用这一批数据更新 World Model、Critic 和 Actor。2048 环境、每轮 24 帧时，每轮产生 49,152 个环境步，每个环境推进 0.48 秒仿真时间。主训练实测每轮约 2.24 秒墙钟时间。

日常训练可用 `--minutes` 指定本次运行的墙钟预算，续训时也按新增时间计算。计时从初始化完成后开始，到点完成当前批次并保存 checkpoint。在线 Worker 已在生成的参考可能在 checkpoint 保存后继续收尾。终端约每 10 秒显示已训练时间和剩余时间，逐轮指标保存在 `progress.jsonl`。性能复现实验可继续按 `--iterations` 指定轮数。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cfg=experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml
scene=logs/m1_unilab_physics_benchmark/scene/scene.xml
run=logs/m1_multiball

# 生成按球数分层的混合库，已有单球库可继续复用。
for n in 1 2 3 4; do
  python -m tools.ball_collection.dynamic_bank --config "$cfg" \
    --ball-count "$n" --count 16 --attempts 100 --workers 2 \
    --seed "$((n * 2000))" --output "$run/repro_bank_$n"
done

# 浏览四球参考，Page Up / Page Down 可切换。
python -m tools.ball_collection.viewer --motion-bank "$run/train_4" --ball-count 4 --once

banks=(--bank logs/m1_dynamic_center32 --bank "$run/train_2" --bank "$run/train_3" --bank "$run/train_4")
common=(--config "$cfg" --scene "$scene" --envs 2048 --steps 24 "${banks[@]}")

# 2048 环境固定与在线 A/B。
python -m supermimic.sugarv2.dynamic_train train "${common[@]}" \
  --iterations 50 --output "$run/repro_fixed"
python -m supermimic.sugarv2.dynamic_train train "${common[@]}" \
  --iterations 50 --output "$run/repro_online" --online-workers 2 --worker-cpus 18 19

# 2048 环境、200 轮 Teacher。
python -m supermimic.sugarv2.dynamic_train train "${common[@]}" \
  --iterations 200 --output "$run/repro_teacher" --online-workers 2 --worker-cpus 18 19 \
  --online-attempts 420 --online-seed 200000 --checkpoint-every 25

# 从 checkpoint 追加 30 分钟训练。
python -m supermimic.sugarv2.dynamic_train train --resume "$run/teacher_2048/teacher.pt" \
  --envs 2048 --steps 24 --minutes 30 --output "$run/repro_resume" \
  --online-workers 2 --worker-cpus 18 19

# 独立集无 RSI、无动作噪声的物理评估。
python -m supermimic.sugarv2.dynamic_train evaluate --checkpoint "$run/teacher_2048/teacher.pt" \
  --bank "$run/eval_1" --bank "$run/eval_2" --bank "$run/eval_3" --bank "$run/eval_4" \
  --output "$run/repro_evaluation.json"

# 四类代表场景真实策略回放，输出包含四球物理 qpos、当前球与实际动作。
for n in 1 2 3 4; do
  python -m supermimic.sugarv2.dynamic_train replay --checkpoint "$run/teacher_2048/teacher.pt" \
    --bank "$run/eval_$n" --ball-count "$n" --output "$run/repro_replay_$n.npz"
done
```
