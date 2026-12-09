# M1 随机单球参考与 command–latent Teacher

2026-12-09 开发快照。分支为 `feat/sugarv2-m1-student`，起点为 `04dcc6260d01712a8e02c86716c4107362a8dfc2`，M1 运动生成基线为 `06897cf0fb4e2ba219989e7f0f9294d439ae8675`。按用户要求在固定库基准完成后停止实验并提交当前状态。

## 实现

- 离线与在线共用单球生成入口。复用已验收的垂直抓放、终点约束接近、抬升恢复、带载先转向再前进和撤离原语。CPU Worker 在进程内复用 MuJoCo 模型、Leg IK、Arm IK 和夹爪标定。每条轨迹仍走解析动力学筛查和全帧几何审核，训练入库以原几何审核判据为准。记录保存种子、配置与源码版本、场景、长度和事件索引。预生成目录以 `index.json` 发布可加载参考，`attempts.jsonl` 保存采样及拒收。 [生成入口](../tools/ball_collection/dynamic_bank.py)
- Motion Bank 使用 75 个 FP32 数值/帧的连续张量与 offset/length 索引。128 到 4096 个环境共享参考帧，每环境保存自己的引用索引、进度和抓放状态。CPU 保存采样库，CUDA 训练端保存同序镜像。在线 worker 以有界队列预取，主进程在 rollout 边界检查完成结果并追加，已运行环境和 Replay 中的整数索引继续有效。下一次真实 Reset 才有机会抽到新增轨迹。离线补充可通过多次传入 `--bank` 加载。 [Motion Bank](../src/supermimic/sugarv2/dynamic_reference.py)
- 仿真使用 UniLab/UniSim 原生 CPU MuJoCo batch。任务在固定篮框坐标中直接采样，篮框是共用模型里的真实静态几何。每环境重置独立的机器人状态和自由球 qpos/qvel，RSI 仅在接触前采样。Reset 只读取张量，不调用 IK、碰撞审核或 XML 编译。物理场景没有抓持等式约束。双指接触、球心偏差、相对速度和抬升共同决定 PICK→PLACE。未达到条件时参考停在安全抬升点，未来窗口也在该事件截断，等待超时后重置。 [物理 Lane](../src/supermimic/sugarv2/dynamic_unilab.py)
- 参考适配器读独立的 `grasp_center_pose_actual_world`，物理端在 `piper_x_gripper_base` 上使用同一工具偏移 `[0, 0, 0.13400027]` m。旧控制 TCP 是 `[0, -0.016, 0.108]` m。旧 79D motion 导出代码保留原 Link7 语义。本次验证了新旧坐标定义及新物理 FK，尚待单独回归验证旧格式导出文件。 [旧导出器](../tools/ball_collection/generate.py)
- 使用原有多步 World Model 拟合和 GAE。Replay 记录整段真实状态、最终执行的 23D 动作、参考 ID、帧、门控状态及终止前状态，终止标记截断跨 Episode 的多步训练。Imagination 用预测状态重算观测、4D 目标、3D 速度命令和未来窗口。训练代码另有固定库模式及 checkpoint 保存、续训和物理回放入口。旧 reference-anchor Teacher 与 checkpoint 入口保留，新模型从头初始化。 [训练入口](../src/supermimic/sugarv2/dynamic_train.py)

| 张量 | 维度和定义 |
| --- | --- |
| Actor 观测 | 93D，机身 10、关节位置与夹爪开度 19、关节速度 23、上一动作 23、夹持中心相对机身位置和 6D 旋转 9、球相对夹持中心位置与速度 6、接触和持球状态 3 |
| 任务 | 4D，Heading Frame 下的球心或合法释放点 XYZ，加 PICK=0 / PLACE=1 |
| 底盘命令 | 3D，同条参考当前帧的 Heading Frame `vx,vy` 和世界竖轴 `wz` |
| 参考编码 | 50 Hz 下偏移 `[0,2,5,10,20,35]`，六帧 × 42D，共 252D，最远 0.70 s |
| Encoder | MLP 252→192→128→64，输出经 `tanh` |
| Actor | MLP 164→256→192→128→23，12 腿位置、4 轮速度、6 臂位置、1 夹爪开度，动作端 `tanh` |
| World Model | 79D 物理状态和 23D 动作，MLP 102→384→384→256→79，预测状态增量 |

## 数据和几何验证

中心投放改变了单球使用的篮内目标点。连续到达、垂直释放、带载运输和完整审核继续使用基线实现。同一批 40 个种子，四球配置继承的偏心点通过 18 条，改用篮框中心通过 32 条。中心版本 8 次拒收中有 7 次碰篮框、1 次轮位超工作空间。按来向切分的八个 45° 区间都有合格参考。四球偏心点的独立批次已测试到 128/270。中心版本目前 32/40，参考长 1294–1603 帧，J2 峰值速度约 1.506 rad/s，峰值加速度 10.174–10.247 rad/s²。 [随机化配置](../experiments/m1_motion_generation/20261209_dynamic_single_ball/randomization.yaml)

| 参数 | 采样配置范围 | 40 次实际范围 | 32 条合格范围 |
| --- | --- | --- | --- |
| 球相对机器人距离 m | 1.48–2.30 | 1.489–2.254 | 1.489–2.254 |
| 球相对初始朝向方位 rad | −0.44–0.44 | −0.434–0.433 | −0.434–0.365 |
| 球到篮框距离 m | 1.85–2.55 | 1.864–2.537 | 1.864–2.537 |
| 采样运输转角 rad | 正负 1.05–2.45 | −2.437–2.429 | −2.437–2.429 |
| 篮框来向 rad | −π–π | −2.651–2.990 | −2.601–2.775 |
| 运输速度 m/s | 0.49–0.56 | 0.491–0.560 | 0.491–0.560 |
| 抓取速度 m/s | 0.09–0.108 | 0.090–0.108 | 0.090–0.108 |
| 投放速度 m/s | 0.05–0.069 | 0.050–0.069 | 0.050–0.069 |

六项时间倍率也独立采样，`prepare/pregrasp/descend/lift/place/release_clearance` 的接受范围分别为 1.471–1.560、1.721–1.806、1.482–1.556、1.661–1.775、1.483–1.586 和 1.904–1.999。机器人初始位置、朝向由各段相对距离、方位和篮框来向共同构造，来向区间统计用于检查进框方向覆盖。

128 环境抽查覆盖 32 个参考 ID 和 112 个不同 RSI 帧。机器人根与球位置最大误差为 0，篮框底面几何位置误差约 24 nm，夹持中心位置误差约 0.52 µm，PICK 和 PLACE 世界目标重建误差均小于 1 µm，当前命令与同帧参考一致。PLACE 数值核验用所指定模式计算目标，物理切换仍依靠真实接触和安全抬升。

## 有界性能和短训

运行环境为 Conda `go2_unilab`，MuJoCo 3.11.0、Torch 2.11.0+cu126、i5-14600KF、RTX 4070 系列 12 GiB、主机内存 15 GiB。缺少的 DAE 读取依赖 `pycollada` 安装在工作区 `logs/m1_dynamic_deps`。主机运行资源沿用原训练配置，模型采集在 CPU，学习更新在 CUDA。表为中心参考固定库，32 条、每轮 24 帧、8 轮。进程峰值 RSS 包含原生仿真，GPU 栏为 PyTorch 峰值保留显存，CPU 是进程消耗的平均逻辑核数。采样包含网络和 Reset，物理栏仅统计 Lane 步进。World Model 均值含首轮冷启动。

| 环境数 | 物理步/s | 采样步/s | 训练步/s | Reset 均值/P95 ms | Gather ms/帧 | Teacher ms/帧 | WM ms/更新 | 峰值 RSS MiB | GPU MiB | CPU 核 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 22,134 | 14,430 | 9,049 | 3.65 / 8.67 | 1.22 | 0.62 | 43.31 | 3500 | 98 | 3.45 |
| 512 | 31,179 | 21,069 | 16,676 | 3.95 / 9.24 | 2.11 | 2.12 | 47.71 | 3591 | 132 | 5.70 |
| 1024 | 33,715 | 23,704 | 20,064 | 4.09 / 8.62 | 3.09 | 3.89 | 44.32 | 3627 | 170 | 6.72 |
| 2048 | 35,139 | 24,980 | 22,090 | 4.46 / 9.05 | 5.13 | 7.83 | 41.33 | 3640 | 256 | 7.38 |
| 4096 | 36,019 | 25,384 | 22,919 | 6.08 / 10.26 | 10.89 | 16.36 | 46.77 | 3895 | 436 | 7.62 |

4096 环境完成 786,432 步和 568 次后续 Reset。固定库 A 组另用 512 环境完成 56 轮，共 688,128 步。物理、采样和训练分别为 30,057、19,165、16,599 步/s，Reset 1,749 次，约 42.2 次/s。Reset 批次均值/P95 为 4.32/10.64 ms，Gather 2.20 ms/帧，Teacher 2.16 ms/帧，World Model 11.39 ms/更新，峰值 RSS 3580 MiB，PyTorch 峰值保留 132 MiB，CPU 平均 5.61 核。B 组按本次收尾要求在第 6 轮后停止，停止前仍使用初始 32 条库，在线新增及实际采样均为 0。完整 A/B、在线吞吐差值和 Worker 正式配额尚待实测。

完整审核的偏心点 32 条生产用 4 Worker，74 次尝试，约 0.53 合格条/s。128 条生产用 4 Worker，270 次尝试，约 0.66 合格条/s。中心 32 条在另一场生成同时运行时完成，4 Worker 约 0.41 合格条/s，此值含资源竞争。偏心点首批平均总生成约 2.8 s/尝试，审核约 1.52 s，其中碰撞约 0.98 s，接触规划约 0.84 s，Piper IK 约 0.19 s，成功轨迹压缩落盘约 0.07 s。单独的逐轨迹碰撞消融计时和同种子 1/2/4/8 Worker 曲线已接入命令，留待下轮运行。生产库仍只纳入完整审核通过的数据。

短训记录中 Encoder、Actor、速度命令输入列及夹爪输出行均有有限的非零梯度，World Model 和 imagined Actor update 完成，保存了 checkpoint。以 4096 环境为例，World Model 第一轮和末轮 loss 分别为 0.222 和 0.122，过程采样的物理稳定抓持和投放均为 0。该结果用于验证训练链路。恢复与物理回放、在线新增的实际采样、500 条中心参考扩容和长时间资源稳定性留待下一轮验证。本次可供比较的并行规模上限是短测 4096，正式规模、初始容量和在线生成配置尚未定稿。 [固定库 4096 运行摘要](../logs/m1_dynamic_scale_4096/summary.json) · [固定库 A 运行摘要](../logs/m1_dynamic_ab_fixed/summary.json)

## 本机复现入口

代码需从仓库根目录运行。物理训练使用本机此前导出的 UniLab 场景 XML，文件需保留其引用的机器人网格。也可传入同一导出流程得到的场景路径。下面训练输出目录应是新目录。生成和固定训练已实际运行。回放、在线 A/B 与碰撞消融的入口已实现，对应验证状态见上文。 [原场景导出入口](../scripts/benchmark_m1_simulation.py)

```bash
conda activate go2_unilab
python -m pip install --no-deps --target "$PWD/logs/m1_dynamic_deps" pycollada
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
scene=logs/m1_unilab_physics_benchmark/scene/scene.xml
bank=logs/m1_dynamic_center32

# 在新目录生成初始库
python -m tools.ball_collection.dynamic_bank --output "$bank" --workers 4 --count 32 --attempts 90

# 按生成记录中的种子选择运动学回放
# 近/远 53/64，左右 72/78，慢/快 49/61，运输转向两侧 60/73
episode=$(python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/next(r["id"] for l in (p/"attempts.jsonl").read_text().splitlines() if (r:=json.loads(l))["accepted"] and r["seed"]==int(sys.argv[2])))' "$bank" 53)
python -m tools.ball_collection.viewer --episode "$episode" --once

# 固定库性能和短程训练
python -m supermimic.sugarv2.dynamic_train train --bank "$bank" --scene "$scene" \
  --output logs/m1_dynamic_repro_fixed --envs 512 --iterations 56 --steps 24

# 在线对照
python -m supermimic.sugarv2.dynamic_train train --bank "$bank" --scene "$scene" \
  --output logs/m1_dynamic_repro_online --envs 512 --iterations 56 --steps 24 \
  --online-workers 2 --worker-cpus 18 19 --online-attempts 64

# 同一批参考的碰撞审核计时消融
python -m tools.ball_collection.benchmark_collision --bank "$bank" \
  --output logs/m1_dynamic_collision_ablation.json

# 物理回放输出状态与动作序列，可加 --viewer
python -m supermimic.sugarv2.dynamic_train replay \
  --checkpoint logs/m1_dynamic_repro_fixed/teacher.pt --steps 1500 \
  --output logs/m1_dynamic_policy_replay.npz
```
