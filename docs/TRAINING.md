# M1 UniLab 训练与复现

`ball_teacher` 和 `ball_distill` 默认使用 UniLab CPU MuJoCo。策略在 CPU 上采样，学习器由 `--device` 选择，通常使用 `cuda:0`。教师的两个算法共用参考划分、物理场景、23 维动作、真实环境奖励和固定回放。

| 教师算法 | 策略和价值更新 |
| --- | --- |
| `--algorithm ppo`（默认） | 用同一批真实 rollout 的 GAE 训练 critic，并用裁剪目标更新策略。支持带辅助约束的场景。 |
| `--algorithm supermimic` | 在真实 rollout 上拟合可微世界模型和 GAE critic。世界模型预热后，通过 12 步想象、可微任务奖励和 critic 尾值反向传播到 actor。使用纯物理场景。 |

SuperMimic 在 CPU 采样时可同时用上一批数据更新 GPU 世界模型。每次采样使用当轮策略快照。学生阶段使用教师标签和混合 rollout 做监督蒸馏。

## 环境与 MJCF

本机训练验证使用 Python 3.12、UniLab 1.5.9、UniSim 2.7.1、MuJoCo 3.11.0 和 CUDA 版 PyTorch 2.11.0。训练用独立环境，因为场景导出和历史复现的 mjlab 依赖 MuJoCo 3.16。已有 `go2_unilab` 环境可直接使用。新建 Python 3.12 环境时安装可用的 CUDA 版 PyTorch，再安装 `unilab[mujoco]==1.5.9`、`mujoco==3.11.0` 和 SciPy。

训练需 Ball Collection V3 数据目录，包含 `dataset_index.jsonl`、参考轨迹和场景元数据。可使用已有场景 XML，或在带 mjlab 与 M1 + Piper-X 资产的 `supermimic` 环境重新导出。导出的网格路径由本机资产决定，换机时应检查路径。资产位置来自 [机器人配置](../src/supermimic/robots/spec.py)。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

dataset="$HOME/AMP-LOCO-M1/experiments/ball_collection_dataset_v1"
scene_dir=logs/m1_unilab_scene

conda run -n supermimic python scripts/benchmark_m1_simulation.py \
  --scene "$scene_dir" export --dataset "$dataset"

scene="$scene_dir/scene.xml"
train_python="$HOME/miniconda3/envs/go2_unilab/bin/python"
```

## 教师训练

使用同一个纯物理场景训练两组教师。每次训练使用新输出目录。

```bash
"$train_python" -m supermimic.sugarv2.ball_teacher \
  --dataset "$dataset" --unilab-scene "$scene" --algorithm ppo \
  --envs 1024 --steps 64 --minutes 120 --device cuda:0 \
  --carry-progress reference_path --output-dir logs/m1_unilab_ppo

"$train_python" -m supermimic.sugarv2.ball_teacher \
  --dataset "$dataset" --unilab-scene "$scene" --algorithm supermimic \
  --envs 1024 --steps 64 --minutes 120 --device cuda:0 \
  --carry-progress reference_path --output-dir logs/m1_unilab_supermimic
```

`--collector-cpus` 可将物理线程绑定到指定 CPU，编号取本机 `lscpu -p=CPU,CORE`。默认预热 8 个 SuperMimic 更新，通过 `--wm-warmup` 调整。辅助 PPO 使用另行导出的 MJCF 和 `--assist-hold`，见 [辅助续训复现](M1_UNILAB_MIGRATION.md#4-复现)。

`--resume-from` 用于同算法续训，`--minutes` 是含历史耗时的总预算。跨算法或从历史 PPO 加想象混合训练迁移时，用 `--initialize-from` 加载兼容的教师权重，开启新预算。固定权重复测使用 `--evaluate-checkpoint`，支持历史教师权重。旧 mjlab 教师可加 `--backend mjlab` 回放，教师和学生的联合复测见 [M1 历史评测命令](M1_SUGAR_EVALUATION.md#4-复现)。

## 学生蒸馏与评测

```bash
"$train_python" -m supermimic.sugarv2.ball_distill \
  --dataset "$dataset" --unilab-scene "$scene" \
  --teacher logs/m1_unilab_ppo/teacher_best.pt \
  --minutes 120 --output-dir logs/m1_unilab_ppo_student
```

也可使用 [教师到学生脚本](../scripts/run_m1_ball_teacher_student.sh) 连续运行两个阶段。设置 `TRAIN_PYTHON`、`DATASET_DIR`、`SCENE_XML` 和 `ALGORITHM=ppo` 或 `ALGORITHM=supermimic`，脚本参数为新输出目录。用 `INITIALIZE_FROM` 初始化教师，或用 `RESUME_FROM` 续训同算法；脚本的 `TEACHER_MINUTES` 表示本次追加时长。蒸馏辅助 PPO 教师时，传入带辅助约束的 `--unilab-scene` 和纯物理 `--unassisted-scene`，以便输出两组固定评测。

`run.json` 记录算法、场景、设备和划分。教师的 `teacher_best.pt` 由验证集回放选出，`teacher_latest.pt` 用于继续训练。比较算法时使用同一纯物理场景和同一测试参考，记录真实 transitions、墙钟、抓取、运输、稳定落框与掉球事件；SuperMimic 的世界模型误差和想象梯度在 `progress.jsonl` 中。

## 单球 Planner–Tracker PPO

新入口使用 UniLab CPU MuJoCo 以 50 Hz 采样，联合更新 Planner 和 Tracker。默认任务 `pickup` 从独立单球场景开始，要求抬球后连续稳定持球 2 秒。`--task place` 启用完整运输、开爪和落框终点。数据、物理诊断和训练实现见 [开发报告](M1_HIERARCHICAL_MANIPULATION_REPORT.md)。

### 数据生成和审计

以下命令从 supermimic 仓库根目录运行，使用本机已有 Conda 环境。生成目录和训练输出目录需要使用新路径。生成器的 `--resume` 复用同一数量和 seed。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
amp_python="$HOME/miniconda3/envs/amp_loco/bin/python"
train_python="$HOME/miniconda3/envs/go2_unilab/bin/python"
generator="$HOME/AMP-LOCO-M1"
dataset="$PWD/data/m1_single_ball"
scene="$PWD/logs/m1_unilab_physics_benchmark/scene/scene.xml"

generation=(--generator "$generator" --output "$dataset" --episodes 150 --seed 141)
CUDA_VISIBLE_DEVICES='' nice -n 12 "$amp_python" scripts/generate_m1_single_ball.py "${generation[@]}"
CUDA_VISIBLE_DEVICES='' nice -n 12 "$amp_python" scripts/generate_m1_single_ball.py "${generation[@]}" --audit-only
"$train_python" -m supermimic.sugarv2.ball_reference "$dataset" --seed 42
```

场景 XML 使用本机已导出的纯物理文件。复制到另一台机器时同步机器人网格并检查 XML 中的资源路径。需要重新导出时，使用本文开头的 benchmark 导出命令和原 Ball Collection 数据。新入口会检查球质量、球半径、篮框尺寸和等式约束。

### 无辅助物理诊断和短程验证

```bash
"$train_python" -m supermimic.sugarv2.ball_diagnosis \
  --dataset "$dataset" --scene "$scene" --output logs/m1_hierarchical/diagnosis_new \
  --history logs/m1_unilab_teacher_assisted_forty_minutes/training/teacher_best.pt

M1_BALL_TEST_DATASET="$dataset" M1_BALL_TEST_SCENE="$scene" \
  "$train_python" -m pytest -q tests/test_m1_hierarchical_ball.py

"$train_python" -m supermimic.sugarv2.ball_train train \
  --dataset "$dataset" --scene "$scene" --task place \
  --envs 32 --steps 128 --iterations 3 --device cpu \
  --output logs/m1_hierarchical/place_smoke_new

"$train_python" -m supermimic.sugarv2.ball_train train \
  --dataset "$dataset" --scene "$scene" \
  --envs 128 --steps 64 --iterations 10 --device cuda:0 \
  --drift-warmup 0 --drift-ramp 3 \
  --output logs/m1_hierarchical/gpu_smoke_new
```

`--history` 为可选参数，使用历史教师在纯物理场景中获得的抓持状态续跑抬升。两项物理回归测试依赖真实场景 XML 和单球数据。CPU smoke 使用 `place` 任务检查全链路。GPU smoke 的 `--drift-warmup 0` 显式提前启用增强，以覆盖 PPO 扰动重放。

### 训练、评估和回放

```bash
run=logs/m1_hierarchical/pickup_4h
"$train_python" -m supermimic.sugarv2.ball_train train \
  --dataset "$dataset" --scene "$scene" --task pickup \
  --envs 1024 --steps 64 --hours 4 --device cuda:0 --seed 42 \
  --output "$run"

"$train_python" -m supermimic.sugarv2.ball_train evaluate \
  --dataset "$dataset" --scene "$scene" --checkpoint "$run/latest.pt" \
  --split validation --output "$run/validation.json" --record "$run/validation.npz"

MUJOCO_GL=egl "$train_python" -m supermimic.sugarv2.ball_replay \
  --scene "$scene" --trace "$run/validation.npz" --output "$run/validation.mp4"
```

`--iterations` 和 `--hours` 二选一。定时训练达到墙钟预算后完成当次 PPO 更新，写入 `latest.pt` 和 `completed.json`。训练过程中每 25 次迭代保存一次，可用 `--save-every` 修改。 `metrics.jsonl` 记录各类初始状态的任务结果、等待时间、PSPI 数量、损失和吞吐。默认在热身期后且从完整起点或 RSI 观察到 1 秒稳定持球后，再逐步启用增强。`--cpu-ids` 可以限制采样线程使用的处理器。

消融使用 `--no-adaptive-reference`、`--no-pspi`、`--no-planner-drift --no-command-drift` 和 `--latent-dim 0`。评估可用 `--zero-latent` 测试现有 checkpoint 对潜变量的敏感性。`--split test` 用于训练和模型选择完成后的独立测试。`--episode` 可回放指定场景，默认记录该 split 的第一个场景。
