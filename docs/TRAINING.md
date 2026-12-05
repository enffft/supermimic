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

## 单球两阶段 PPO

Tracker 先用参考命令训练。Planner 阶段加载同一 Tracker 并固定其参数。两阶段沿用 UniLab CPU MuJoCo 以 50 Hz 采样和 CUDA 学习。默认 `pickup` 要求真实离地后连续持球 2 秒，`place` 覆盖运输、释放和稳定落框。[开发报告](M1_HIERARCHICAL_MANIPULATION_REPORT.md)

### 数据和场景

以下命令从 supermimic 仓库根目录运行。已有数据的路径为 `data/m1_single_ball`，其中 120 个场景用于训练、15 个用于验证、15 个用于最终测试。训练使用轴对齐篮框、纯物理单球 XML。重新导出场景可用本页前面的 benchmark 命令和原 Ball Collection 数据。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
train_python="$HOME/miniconda3/envs/go2_unilab/bin/python"
amp_python="$HOME/miniconda3/envs/amp_loco/bin/python"
dataset="$PWD/data/m1_single_ball"
scene="$PWD/logs/m1_unilab_physics_benchmark/scene/scene.xml"
```

仅在需要重新生成时使用新输出目录。生成器续跑使用原数量与 seed，并加 `--resume`。

```bash
generated="$PWD/data/m1_single_ball_reproduction"
generation=(--generator "$HOME/AMP-LOCO-M1" --output "$generated" --episodes 150 --seed 141)
CUDA_VISIBLE_DEVICES='' nice -n 12 "$amp_python" scripts/generate_m1_single_ball.py "${generation[@]}"
CUDA_VISIBLE_DEVICES='' nice -n 12 "$amp_python" scripts/generate_m1_single_ball.py "${generation[@]}" --audit-only
"$train_python" -m supermimic.sugarv2.ball_reference "$generated" --seed 42
```

### 阶段一和续训

```bash
tracker_run=logs/m1_tracker_refactor/tracker_1h_reproduction
"$train_python" -m supermimic.sugarv2.ball_train train --stage tracker --task pickup \
  --dataset "$dataset" --scene "$scene" --output "$tracker_run" \
  --envs 1024 --steps 64 --hours 1 --device cuda:0 --seed 42 --assist-hold

"$train_python" -m supermimic.sugarv2.ball_train train --stage tracker --task pickup \
  --dataset "$dataset" --scene "$scene" --output "${tracker_run}_continued" \
  --resume "$tracker_run/tracker_latest.pt" --iterations 100 --assist-hold
```

使用 `--iterations` 或 `--hours` 指定本次训练预算。定时预算扣除独立验证的时间。`tracker_latest.pt` 按保存周期更新，`tracker_best.pt` 由无助力、完整起点的验证结果选择。`--resume` 在新目录继续权重与优化器，采样环境和 PSPI 重新初始化。用 `--validate-every`、`--save-every` 设置周期。

`--assist-hold` 只在真实双指夹持且球已连续离地后启用限力稳定，开爪撤力。省略该参数时使用纯物理训练。独立评估默认关闭助力，可另加 `--assist-hold` 做同 checkpoint 的配对诊断。`--latent-dim 0`、`--no-pspi`、`--reference-clock continuous` 或 `--reference-clock fixed` 可用来做对照。`--std 0.30` 覆盖按关节组设置的默认探索幅度。两项漂移默认关闭。显式漂移参数只适用于 Planner 阶段。

### 阶段二

用已验证的同任务 Tracker 初始化 Planner，Tracker 与内部 latent 一起冻结。训练 `place` 需要同任务的放框 Tracker 权重。

```bash
planner_run=logs/m1_tracker_refactor/planner_smoke
"$train_python" -m supermimic.sugarv2.ball_train train --stage planner --task pickup \
  --tracker-checkpoint "$tracker_run/tracker_best.pt" \
  --dataset "$dataset" --scene "$scene" --output "$planner_run" \
  --envs 128 --steps 64 --iterations 10 --device cuda:0

"$train_python" -m supermimic.sugarv2.ball_train evaluate \
  --dataset "$dataset" --scene "$scene" --checkpoint "$planner_run/planner_best.pt" \
  --split validation --output "$planner_run/independent_validation.json"
```

### Tracker 独立评估、诊断和回放

```bash
"$train_python" -m supermimic.sugarv2.ball_train evaluate \
  --dataset "$dataset" --scene "$scene" --checkpoint "$tracker_run/tracker_best.pt" \
  --split validation --output "$tracker_run/independent_validation.json" --record "$tracker_run/validation.npz"

"$train_python" -m supermimic.sugarv2.ball_train evaluate \
  --dataset "$dataset" --scene "$scene" --checkpoint "$tracker_run/tracker_best.pt" \
  --split test --output "$tracker_run/independent_test.json"

MUJOCO_GL=egl "$train_python" -m supermimic.sugarv2.ball_replay \
  --scene "$scene" --trace "$tracker_run/validation.npz" --output "$tracker_run/validation.mp4"

"$train_python" -m supermimic.sugarv2.ball_diagnosis \
  --dataset "$dataset" --scene "$scene" --output logs/m1_tracker_refactor/diagnosis_new \
  --history logs/m1_unilab_teacher_assisted_forty_minutes/training/teacher_best.pt

M1_BALL_TEST_DATASET="$dataset" M1_BALL_TEST_SCENE="$scene" \
  "$train_python" -m pytest -q tests/test_m1_hierarchical_ball.py
```

评估根据 checkpoint 选择参考条件或自主 Planner 链路。使用 `--episode` 选择回放场景，使用 `--zero-latent` 测试该 checkpoint 的 latent 敏感性。旧的联合策略 checkpoint 继续用 `evaluate` 读取，训练基线留在 `logs/m1_hierarchical/pickup_4h`。

多样移动操作共享教师、1024 环境分配与训练后配对评估见 [M1 多任务 SuperMimic](M1_MULTITASK_SUPERMIMIC.md)。
