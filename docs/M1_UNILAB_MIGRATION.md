# M1 迁移 UniLab 的可行性与吞吐评测

报告版本 1.2，2026-12-01。M1 在 `ws_supermimic_sugarv2` 的 `feat/sugarv2-m1-student` 工作树评测。外部参考为本机 UniLab `794c0bbd`、Uni-SuperMimic `bc4d172`、Go2W unified `a9fe674` 及实际历史运行。 [M1 后端基准](../scripts/benchmark_m1_simulation.py)

本文记录迁移阶段的混合训练短测和历史辅助 PPO 续训。当前教师的独立 PPO 与 SuperMimic 启动命令见 [训练与复现](TRAINING.md)。

## 1. 以前为什么能快

**并行 CPU 物理和异步训练是两个层次。** 在本机 UniLab 1.5.9，CPU MuJoCo 后端由 `unisim-core` 的 `MuJoCoBackend` 使用 `mjbatch.Batch` 原生线程池并行推进多个环境。Python 每个控制步提交一个成批命令，状态留在 CPU，既能使用多核，又避免让物理与神经网络在同一块 GPU 上排队。该能力同步跑也能获得。APPO 和 SAC/FlashSAC 则进一步把 collector 和 learner 分进程。APPO 通过 `TensorRolloutRingBuffer` 和 `SharedWeightSync` 在 learner 更新第 N 批时采集第 N+1 批，使用 V-trace 处理策略滞后。SAC/FlashSAC 的有界 shared-memory ingress、pinned H2D 和设备双缓冲则重叠下一批的数据转移／采样与本批更新。框架的标准 PPO 与这里查到的 Uni-SuperMimic 路径使用同进程串行采集、更新。 [UniLab 运行时](../../ws_go2_unilab/UniLab/docs/sphinx/source/en/4-developer_guide/1-architecture/2-runtime_model.md) · [APPO 实现说明](../../ws_go2_unilab/UniLab/docs/sphinx/source/zh_CN/2-user_guide/2-algorithms/2-appo.md) · [SAC 实现说明](../../ws_go2_unilab/UniLab/docs/sphinx/source/en/2-user_guide/2-algorithms/3-sac.md)

| 本机历史任务 | 环境数 | 实际 transitions / 墙钟 | 路径 |
|---|---:|---:|---|
| Go2W PPO 两小时训练 | 4,096 | 70,385,664 / 7,200.40 s ≈ 9,775/s | CPU MuJoCo 并行步进、GPU PPO。`Go2WPpoEnv.step` 每步把动作转 CPU，再把观测和奖励转 GPU，完整 rollout 后才更新。 |
| Go2W SuperMimic 距离课程续训 | 4,096 | 97,001,472 / 12,600.36 s ≈ 7,698/s | CPU MuJoCo、GPU learner。`train()` 每轮先 `collect()`，再更新 world model 和策略，`utd=0.4`。 |
| M1 散布球教师辅助续训 | 1,024 | 65,536 / 25.63 s ≈ 2,557/s | GPU mjlab 物理与 PPO 串行。 |
| M1 散布球学生蒸馏 | 1,024 | 65,536 / 25.24 s ≈ 2,597/s | GPU mjlab 物理与动作蒸馏串行。 |

Go2W 两组数字为运行记录的墙钟均值，M1 为训练日志相邻更新的中位耗时。Go2W 有 16 个执行器，M1 抓球场景有 24 个执行器，另含球的自由根、指尖网格、篮框及接触感知。Go2W 也用了更多并行环境和不同的网络更新预算。这些对比阐明已经启用的加速路径；同一 M1 的因果对照见下一节。 [Go2W PPO 记录](../../ws_go2_unilab/runs/go2w_ppo_2h_20261115/training/summary.json) · [Go2W PPO 采样](../../ws_go2_unilab/Uni-SuperMimic-unified/src/unisupermimic/tasks/velocity/go2w/ppo.py) · [Go2W SuperMimic 续训](../../ws_go2_unilab/runs/go2w_distance_resume_3p5h_20261118/training_summary.json) · [Uni-SuperMimic learner](../../ws_go2_unilab/Uni-SuperMimic/src/unisupermimic/rl/algos/supermimic/learner.py) · [M1 教师](../logs/m1_assisted_ball_teacher_student_20261130/teacher/progress.jsonl) · [M1 学生](../logs/m1_assisted_ball_teacher_student_20261130/student/progress.jsonl)

M1 当前的 `collect()` 在同一设备逐步算策略、执行物理、读取任务状态，再运行 PPO 或蒸馏。终止索引的 `nonzero` 在 CUDA 上也会同步主机。驱动 535.230.02 提供 CUDA 12.2，当前两套 Warp 后端都因此禁用 CUDA Graph。GPU 物理与学习器串行，加上大量小 kernel 和每步同步，是 M1 这条运行路径的可观测成本。整理后的训练入口已去掉原样保留的通用 WBC 观测历史与重复的旧奖励计算，并增加 `rollout_s`、`learner_s` 与 `transitions`，后续可定位阶段耗时。 [M1 教师采样](../src/supermimic/sugarv2/ball_teacher.py) · [M1 学生采样](../src/supermimic/sugarv2/ball_distill.py)

## 2. 同一 M1 场景的三路实测

主机为 i5-14600KF 与 RTX 4070 SUPER 12 GiB。UniLab CPU 固定 14 个物理核，每核一个线程。三种后端读取同一份无夹持辅助的 M1 + Piper-X、自由球与篮框 MJCF，相同的 `qpos/qvel`、5 ms 物理步长、4 子步和电机控制。每组预热 32 帧，重新初始化并计时 3 次各 128 帧，以中位耗时算控制 transitions/s。计时覆盖裸后端控制与步进。动作来自同一参考的接近阶段，球未受拨动，其结果应和完整训练吞吐分开阅读。

| 环境数 | 当前 mjlab GPU | UniLab GPU `mjwarp` | UniLab CPU `mujoco` | CPU / 当前 mjlab GPU |
|---:|---:|---:|---:|---:|
| 512 | 3,358/s | 1,801/s | 48,878/s | 14.55× |
| 1,024 | 3,653/s | 1,878/s | 50,418/s | 13.80× |

1,024 环境、128 帧计时中位数为 35.88／69.80／2.60 s。当前 M1 的硬件组合上，UniLab 的原生 CPU 并行物理是最值得迁移的执行路径。日志中的 13.80× 是物理步进对照。端到端训练还需计算模型推理、观测、奖励、reset 与接触传感器、跨设备传输、评测和学习器。 [mjlab 512](../results/m1_ball_evaluation/mjlab_512.json) · [UniLab GPU 512](../results/m1_ball_evaluation/unilab_512.json) · [UniLab CPU 512](../results/m1_ball_evaluation/unilab_cpu_512.json) · [mjlab 1024](../results/m1_ball_evaluation/mjlab_1024.json) · [UniLab GPU 1024](../results/m1_ball_evaluation/unilab_1024.json) · [UniLab CPU 1024](../results/m1_ball_evaluation/unilab_cpu_1024.json)

| 栈 | MuJoCo / MuJoCo Warp | Warp | Torch |
|---|---|---|---|
| `supermimic` / mjlab | 3.16.0 / 3.16.0 | 1.18.0+cu12 | 2.11.0+cu126 |
| `go2_unilab` / UniLab 1.5.9 / `unisim-core` 2.7.1 | 3.11.0 / 3.11.0 | 1.16.0 | 2.11.0+cu126 |

1,024 环境短序列跑完后，抽查首个环境，UniLab CPU 与 mjlab 的根位置相差 0.24 mm，最大关节位置差约 0.0125 rad。该数值覆盖 2.56 s 接近回放。UniLab GPU 的 MuJoCo Warp 3.11 对部分圆柱／网格组合给出 MULTICCD 限制。两个运行时的版本和求解器实现均有差异，轮载、双指夹持和落框要用事件级对照验收。 [CPU 原始结果](../results/m1_ball_evaluation/unilab_cpu_1024.json) · [GPU 原始结果](../results/m1_ball_evaluation/mjlab_1024.json)

只分配 6 个性能核给 CPU 物理时，1,024 环境测得 36,321 控制步/s。正式教师采样使用 6 个性能核和 6 个能效核，另留两个能效核给主进程和系统。 [6 核原始结果](../results/m1_ball_evaluation/unilab_cpu_performance_cores.json)

## 3. 具体迁移顺序

```mermaid
flowchart LR
    A[CPU MuJoCo 批量仿真与策略推理] --> B[共享内存中的完整 rollout]
    B --> C[GPU 蒸馏或 APPO 更新]
    C --> D[发布版本化策略权重]
    D --> A
```

1. **先移植 M1 环境契约并搭同步基线。** 用 `create_backend("mujoco", ...)`、CPU `TorchEnv` 和已有 `ManagerBasedRlEnv` 注册 M1。先做 WBC，保留 9 维任务命令、22 维电机控制、四元数顺序、轮速度 rad/s 和腿臂位置 rad，再接入抓球场景的夹爪。CPU 批量提交 reset 并读取所需的 qpos/qvel、TCP、轮载、夹爪和篮框传感器，对齐输入输出的 step 时相。用同 checkpoint 对比站起、滚动、横移、偏航、双指触球、持球滑移、碰框与落框，确认求解器差异和动作方向。 [Go2 环境接线](../../ws_go2_unilab/Uni-SuperMimic/src/unisupermimic/tasks/velocity/go2/env.py) · [M1 动作契约](../src/supermimic/envs/actions.py) · [WBC 评测](../scripts/evaluate_m1_wbc.py)
2. **先让学生蒸馏的采样和学习重叠。** 冻结教师和 CPU collector 中的单批学生快照，在 CPU 内做策略推理、物理和监督标签。每个 rollout 写入固定形状的观测、教师目标与阶段权重，记录场景、接触阶段和学生策略版本。复用 UniLab `AsyncRunner`、`TensorRolloutRingBuffer` 和 `SharedWeightSync`，使用有界队列和 pinned staging 一次提交整批到 GPU，吞吐和策略新鲜度均需记录。学生 MSE 有明确教师标签，异步时主要控制采样状态分布偏移；可以从队列深度 1 和允许最多一个旧版本起测。 [异步基础设施](../../ws_go2_unilab/UniLab/src/unilab/rl/runtime/async_runner.py) · [APPO collector / weight sync](../../ws_go2_unilab/UniLab/src/unilab/rl/algos/appo/worker.py) · [M1 蒸馏](../src/supermimic/sugarv2/ball_distill.py)
3. **教师 PPO 保证操作者概率语义。** 同步基线保持原 PPO、GAE 和更新次数。引入异步时，保存行为策略版本、采样 `log_prob`、终止与超时后的 bootstrap；采用 UniLab APPO/V-trace 的滞后修正并单独比较样本效率。如果继续使用 SuperMimic，可先把 world model 数据拟合与采样解耦，再核验 actor、critic 和固定 horizon 想象的策略版本。Go2W 的高吞吐本身没有验证这部分的等价性。 [APPO learner](../../ws_go2_unilab/UniLab/src/unilab/rl/algos/appo/learner.py) · [M1 教师 PPO](../src/supermimic/sugarv2/ball_teacher.py)
4. **按相同任务核算异步收益。** 同一机器和软件栈、相同场景和种子、相同 1,024 环境与 64 步。顺序对照现有 mjlab、UniLab CPU 同步、UniLab CPU/GPU 异步。记录 CPU 采样、数据传输、GPU 更新、collector 等待、learner 等待、策略滞后、内存和 3 个固定种子的评价指标。顺序时间近似 `采样 + 更新 + 传输`，流水线稳态近似 `max(采样, 更新) + 未覆盖开销`。加速来源用实际时间线验证，学习进度用等墙钟和等 transitions 下的物理抓取、运输、落框验证。

### 已接通的教师训练

`UniLabBallEnv` 通过 `TensorIOSpec` 将 qpos/qvel、TCP 位姿、双指触点、框底接触和机器人碰框感知打包为 CPU 状态。每个环境步一次提交 24 个物理执行器的控制，复用原教师的 23 维策略输出、参考状态重置、采样目标、抓放奖励和判据。CPU 的 `qpos/qvel` 读到步末状态，派生位姿及接触为 MuJoCo 的最后子步时相。现阶段使用导出 MJCF 的名义摩擦，mjlab 的启动随机摩擦对照单列。相同参考的首帧重置和四组电机目标已与原来 mjlab 导出的输入在 `1e-5` 内一致。 [UniLab 教师环境](../src/supermimic/sugarv2/ball_unilab.py)

CPU 线程持有当前教师和 critic 的快照并完成整批 rollout，GPU 更新上一批缓存的 world model，随后整批数据移到 GPU，完成新样本的 world model、PPO 更新和 imagination。CPU 采样与旧样本 world model 更新可重叠，PPO 继续使用当轮行为策略数据，从而保留现有 PPO 的采样契约。128 环境短测从第 295 次更新恢复到第 361 次，覆盖权重同步、并行回放更新、critic 适配、PPO、imagination、检查点写入及验证。 [短测记录](../logs/m1_unilab_teacher_preflight_fixed/progress.jsonl) · [教师训练入口](../src/supermimic/sugarv2/ball_teacher.py)

辅助版本使用单独导出的带 CONNECT 约束的 MJCF，初始约束关闭。使用 MuJoCo `mjbatch` 的批量 `eq_active` 和 `eq_data`，在物理抓取确认后按环境设锚点、开约束，在合法投放或提前松爪后关约束。UniSim 2.7.1 的公开接口没有等式模型字段，当前这部分通过后端内的原生池访问，需要在升级 UniSim 时重验。辅助奖励的原训练循环只做 PPO，正式辅助训练的速度收益来自 CPU 批量采样、批量送入 GPU 和 GPU 策略更新。 [辅助短测](../logs/m1_unilab_teacher_assisted_preflight/run.json) · [等式绑定](../src/supermimic/sugarv2/ball_unilab.py)

## 4. 复现

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scene=logs/m1_unilab_physics_recheck/scene

conda run -n supermimic python scripts/benchmark_m1_simulation.py \
  --scene "$scene" export --dataset "$HOME/AMP-LOCO-M1/experiments/ball_collection_dataset_v1"

conda run -n supermimic python scripts/benchmark_m1_simulation.py \
  --scene "$scene" measure --backend mjlab --envs 1024 --output logs/m1_unilab_physics_recheck/mjlab.json

conda run -n go2_unilab python scripts/benchmark_m1_simulation.py \
  --scene "$scene" measure --backend unilab --envs 1024 --output logs/m1_unilab_physics_recheck/unilab_gpu.json

conda run -n go2_unilab python scripts/benchmark_m1_simulation.py \
  --scene "$scene" measure --backend unilab-cpu --envs 1024 \
  --cpu-ids 0 2 4 6 8 10 12 13 14 15 16 17 18 19 --output logs/m1_unilab_physics_recheck/unilab_cpu.json
```

场景导出保留本机 M1 URDF 转换后的网格路径。换主机时重新导出，并以新机器的 `lscpu -p=CPU,CORE` 选择每个物理核的一个 CPU ID。

教师续训入口默认打开辅助，在训练前后均跑辅助与纯物理两种评测。使用新场景目录时传入两种 XML。

```bash
assisted=logs/m1_unilab_physics_recheck/assisted_scene
conda run -n supermimic python scripts/benchmark_m1_simulation.py \
  --scene "$assisted" export --dataset "$HOME/AMP-LOCO-M1/experiments/ball_collection_dataset_v1" --assist-hold

SCENE_XML="$scene/scene.xml" ASSISTED_SCENE_XML="$assisted/scene.xml" \
  scripts/run_m1_unilab_teacher.sh logs/m1_unilab_teacher_repro
```

这次正式辅助续训在 40 分钟内完成 65,011,712 个真实 transitions，实测约 27,072 控制步/s。 [续训报告](M1_UNILAB_TEACHER_EVALUATION.md)
