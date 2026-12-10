# CoMotive M1 轮足跟踪与 AR(1) 探索续训

60 分钟续训改善了机身、轮心和 TCP 的参考跟踪。20 个独立场景中，四轮位置 RMSE 下降 61%，TCP 最近球心距离中位数从 27.44 cm 降到 0.75 cm。三个固定转向片段的轮心轨迹更接近参考，离地高度和对角支撑切换仍偏离参考。两份策略均为 0/20 失稳、0/20 真实抓取和 0/20 投放。 [评估数据](../results/m1_wheel_tracking_ar1/evaluation_pair.json) · [转向曲线](../results/m1_wheel_tracking_ar1/wheel_clearance_turns.png)

## 算法与接口

轮足奖励按 FAR、FBL、RAR、RBL 四个轮轴原点独立计算。用 $e_i$ 表示预测和参考在完整机身系的第 $i$ 个轮心位置的平方欧氏距离。新增的奖励为

$$
r_{\mathrm{wheelpos}}=\frac{w}{4}\sum_{i=1}^{4}\exp(-e_i/\sigma^2),
\qquad w=1.0,\quad \sigma=0.04\,\mathrm{m}.
$$

两个 FK 都在完整机身坐标系求值。12 个关节角沿用 Teacher 的交错顺序，提取时跳过四个轮速动作槽。解析 FK 复用生成器校验过的 URDF 链，按 ABAD 的 X 轴和 HIP、KNEE 的 Y 轴组合位移。前后腿角度沿用 URDF 的带符号关节坐标。左右侧向偏置来自各关节的原始安装位移。FK 的终点是 MuJoCo 的 `FOOT_LINK` body 原点，轮轴自转对该点的坐标无影响。几何在首次使用时解析，按设备和 dtype 缓存。实际和参考 FK 都按 batch 计算。参考使用已对齐 packed frame 中的关节数据，因此在线增库沿用相同索引流程，无需扩展 Motion Bank 格式。 [FK](../src/supermimic/sugarv2/dynamic_wheels.py) · [生成器几何](../tools/ball_collection/kinematics.py)

真实路径和 imagination 在同一个 `MotionBank.dense_reward` 中打分，并使用同一套 `RewardConfig`。真实路径读取步进后、重置前且仍对应当前目标球的状态。Imagination 读取 World Model 的预测关节位置，在原有换球和终止掩码下累计奖励。将权重设为 0 可复现此前的奖励。既有 reward 项保留原尺度。Critic bootstrap 上界由默认 2170 增至 2270。条件接口沿用 93D 状态观测、4D goal、3D command、252D 参考和 64D latent，Actor 输入 164D、输出 23D，World Model 状态 79D。 [奖励](../src/supermimic/sugarv2/dynamic_reference.py) · [想象 rollout](../src/supermimic/sugarv2/dynamic_learning.py)

真实采样在 tanh 前加入 `epsilon_t = rho * epsilon_(t-1) + std * sqrt(1-rho^2) * xi_t`。默认 `rho=0.95`、`std=0.12`，20 ms 下时间尺度 0.390 s，innovation 的标准差约 0.03747。每个环境和动作维度分别维护噪声，首次和真实 reset 从稳态分布初始化。24 步分块、Actor 权重刷新和正常换球均延续上次扰动。采样用已存档的 Torch CPU RNG。续训重建物理环境和 Replay，因此新环境从新的稳态扰动开始。固定动作 World Model 验证、Actor imagination、evaluate 和 play 都不调用探索采样。回放动作沿用实际命令的原始归一化记录，World Model 使用和物理执行器相同的归一化裁剪。 [采样](../src/supermimic/sugarv2/dynamic_exploration.py) · [训练入口](../src/supermimic/sugarv2/dynamic_train.py)

`exploration.mode: iid` 恢复逐帧独立高斯。两种模式都支持 `std=0`，此时真实采样直接使用 `tanh(mean)`，也不消耗探索随机数。显式 `--std` 优先于本次 YAML。续训省略 YAML 时使用 checkpoint 的有效探索配置。来源 `cli`、`configuration` 或 `checkpoint` 写入元数据，同时存储实际生效的配置。旧 checkpoint 缺失的字段按 `wheel_position_weight=0` 和 `iid` 读取，标准差优先采用原 checkpoint 中的 CLI 记录。指定 `--allow-reward-exploration-migration` 后，允许改动轮足两项参数、探索配置和已知的 reward 版本。原有奖励配置、学习配置、WM 状态表示和动作归一化仍做兼容检查。 [正式配置](../configs/m1_supermimic_aligned.yaml)

## 续训起点与验证

起点是 `logs/m1_multiball/teacher_aligned_2048_assist_resume_20261210_140123/teacher.pt`。该 checkpoint 是 aligned v3 schema，第 272 采集块、13,369,344 控制步、1,304 学习周期、Replay credit 1.60，Actor 已完成预热。它保存了 473 个 reference ID 及其路径，以及 Actor 和 Encoder、WM、Critic 和三套优化器。续训从上一轮在线日志补入结束时已生成并通过既有审核的 2 条参考，实际以 475 条开始。持球辅助继承为开启，只在真实抓取后生效。 [预检与 checkpoint 信息](../results/m1_wheel_tracking_ar1/preflight.json)

上线前完成了 URDF 对照、实际训练 MuJoCo XML 的四轮 FK 和圆柱净空对照、参考 `episode.npz::wheel_center_fk` 对照、CPU/CUDA 一致性和 autograd 检查。样本覆盖出生、直行滚动、转向摆轮、下蹲及随机合法姿态，并随机改变轮轴角进行验证。奖励测试覆盖四轮完全匹配、单轮偏差、参考抬轮和无意义抬轮、零权重等价，以及从隔离出的轮足回报经预测状态和冻结的 WM 反传至 Actor。另检查了 2170/2270 上界。 [测试](../tests/test_m1_supermimic_alignment.py)

无迁移标志的 CLI 续训被拒绝，修改 WM horizon、Actor 学习率或旧夹爪奖励也被拒绝。零更新迁移逐位核对了三套网络（Teacher 内含 Encoder）、三套优化器、累计步数、迭代、学习周期、Replay credit 及 Actor 就绪标志。用固定输入得到的迁移前后 Actor 输出最大绝对差为 0。CPU smoke 用 32 环境和仓库的有界 smoke 学习参数。CUDA smoke 用 512 环境从第 272 块恢复，执行正式 WM 和 Actor 配置。两次均实际更新 WM、Actor 和 Critic，CUDA smoke 在线接收 2 条参考。正式实验重新从第 272 块加载。 [预检汇总](../results/m1_wheel_tracking_ar1/preflight.json)

400 个实际训练 XML 构型的最大轮心偏差为 $7.1\times10^{-8}$ m，导出参考的最大偏差为 $9.6\times10^{-8}$ m，均低于 1 mm 阈值。另对照 24 个 URDF 构型，FP64 最大误差为 $1.6\times10^{-16}$ m。CUDA FP32 输出和梯度与 CPU 的绝对容差均为 $10^{-6}$。4,096 步、16 环境、23 维的合成噪声均值 −0.00069，标准差 0.11985，lag-1 相关 0.94985。23 项测试通过。CPU smoke 完成 6 次 WM、2 次 Actor、4 次 Critic 更新，CUDA smoke 分别完成 60、6、120 次更新，Torch 峰值 CUDA reserved memory 为 3,862 MiB。 [数值与运行结果](../results/m1_wheel_tracking_ar1/preflight.json) · [测试](../tests/test_m1_supermimic_alignment.py)

## 正式训练

从第 272 块续训到第 382 块。2,048 个环境按原配置训练 110 个采集块，追加 5,406,720 个真实控制步，总计 18,776,064 步。计时为 3,602.07 秒，在预算耗尽后写入最终 checkpoint。学习周期从 1,304 增至 1,829，完成 5,250 次 WM、525 次 Actor 和 10,500 次 Critic 更新。累计实际 Replay Ratio 15.96×，有效预测量 15.84×。原 checkpoint 的 473 个参考 ID 全部保留，含上一轮日志补入的 2 条，实际从 475 条增至 500 条。当前运行接收 25 条新参考。训练中 11,505 个结束场景有 5 次失稳，真实抓取、投放、辅助介入均为 0。 [训练统计及最终权重元数据](../results/m1_wheel_tracking_ar1/training.json)

| 真实采样和学习指标 | 首 10 块均值 | 末 10 块均值 |
| --- | ---: | ---: |
| 平均真实奖励 | 3.849 | 4.540 |
| 轮足位置奖励 | 0.229 | 0.318 |
| 轮足位置 RMSE m | 0.0834 | 0.0621 |
| Base-frame X / Y / Z RMSE m | 0.0582 / 0.0413 / 0.0430 | 0.0278 / 0.0241 / 0.0500 |
| 机身位置距离均值 m | 0.0651 | 0.0729 |
| 机身姿态误差均值 rad | 0.1209 | 0.1023 |
| 底盘 vx / vy / wz MAE | 0.0654 / 0.0640 / 0.2638 | 0.0702 / 0.0555 / 0.2732 |
| TCP 距离误差均值 m | 0.0750 | 0.0477 |
| 探索标准差 / lag-1 相关 / RMS | 0.11990 / 0.94992 / 0.11990 | 0.11969 / 0.94979 / 0.11969 |
| Actor loss / 梯度范数 | −392.10 / 195.02 | −393.46 / 198.57 |
| Critic loss / 预测价值均值 | 137.33 / 389.23 | 378.26 / 393.69 |
| WM loss / 梯度范数 | 0.01636 / 1.006 | 0.00752 / 0.802 |

训练日志显示轮心误差的下降集中在机身系 X、Y，Z RMSE 从 4.30 cm 增至 5.00 cm。Critic 预测价值小幅上升，末 10 块 loss 高于首段。训练梯度和逐块统计均为有限值。最终留出的 8 步 World Model 验证测得腿位置 RMSE 0.00622 rad、TCP 位置 RMSE 5.13 mm。 [训练统计](../results/m1_wheel_tracking_ar1/training.json)

### 吞吐与资源

| 实测 | 上轮持球辅助续训 | 本轮 60 分钟 |
| --- | ---: | ---: |
| 端到端物理步/秒 | 1,431.2 | 1,501.0 |
| 物理步进段物理步/秒 | 36,166 | 37,295 |
| 整个真实采样段物理步/秒 | 23,040 | 25,765 |
| Actor imagination/BPTT 每次更新秒数 | 3.705 | 3.665 |
| WM 每次更新秒数 | 0.2920 | 0.2732 |
| CUDA reserved 峰值 MiB | 4,828 | 4,124 |

上一轮两段合计实测 1,485.2 步/秒，任务给出的近似基线为 1,476 步/秒。本轮端到端吞吐较前次合计高 1.1%，较直接可比的上一轮辅助阶段高 4.9%。Actor 整次更新用时相近，观察到的训练负担包含 FK 与奖励计算，也包含运行阶段的资源和在线增库差异。宿主机采样可用内存最低 3,742 MiB，GPU 监测显存峰值 4,850 MiB。线上奖励继续按 batch 直接计算参考 FK，现有吞吐下保留原 Motion Bank 存储布局。 [性能记录](../results/m1_wheel_tracking_ar1/training.json)

## 独立评估

使用相同的 20 个场景、同一出生帧、无探索及无持球辅助。两份策略在每场都执行了相同的有效步数，合计 10,832 帧。总体 RMSE 在实际帧上汇总。最近球心距离取每场首目标的物理步后最小值，再在 20 场取中位数。 [基线逐场](../results/m1_wheel_tracking_ar1/evaluation_before.json) · [续训后逐场](../results/m1_wheel_tracking_ar1/evaluation_after.json)

| 指标 | 约 150 min | 约 210 min |
| --- | ---: | ---: |
| 累计真实控制步 | 13,369,344 | 18,776,064 |
| 失稳场景数 | 0/20 | 0/20 |
| Base XY RMSE m | 0.2126 | 0.0587 |
| Base yaw RMSE rad | 0.2629 | 0.1174 |
| Base 线速度 RMSE m/s | 0.0819 | 0.0615 |
| Base yaw rate RMSE rad/s | 0.1873 | 0.2783 |
| 四轮轮心位置 RMSE m | 0.1245 | 0.0486 |
| 三个转向片段离地高度 RMSE cm | 2.17 | 2.13 |
| TCP 位置 RMSE m | 0.3082 | 0.0222 |
| TCP 最近球心距离中位数 m | 0.27439 | 0.00751 |
| 真实抓取 / 投放 | 0 / 0 | 0 / 0 |

四轮位置、机身 XY、TCP 的 RMSE 以及最近球心距离均在 20/20 场改善。19/20 场 yaw 角误差下降，yaw rate RMSE 只在 4/20 场下降。有任一夹指触球的场景从 2 增至 5，双指触球场景仍为 0。最近球心时，两指各自实际开度的场景中位数仍约 49.5 mm，接近 50 mm 上限。 [配对统计](../results/m1_wheel_tracking_ar1/evaluation_pair.json)

### 转向与轮地接触

三个窗口均在两份权重中完整走过，合计 270 个匹配帧。四轮轮心 RMSE 从 10.24 cm 降到 3.78 cm，yaw 角 RMSE 从 0.205 降到 0.192 rad。这些窗口的 Base XY RMSE 从 4.19 cm 升到 7.72 cm，yaw rate RMSE 从 0.295 升到 0.473 rad/s。转向阶段的改善主要体现在相对机身的轮心位置。 [转向逐场统计](../results/m1_wheel_tracking_ar1/turning_metrics.json)

| 场景 Seed | 续训前峰值 cm（FAR / FBL / RAR / RBL） | 续训后峰值 cm（FAR / FBL / RAR / RBL） |
| ---: | --- | --- |
| 91201 | −0.14 / 0.01 / 0.00 / −0.15 | 0.08 / 0.99 / −0.02 / −0.10 |
| 91305 | 0.83 / 0.02 / −0.07 / 5.21 | 1.97 / 0.54 / 0.03 / −0.04 |
| 91402 | −0.13 / 0.01 / 0.00 / −0.15 | 0.09 / 0.91 / 0.00 / −0.10 |

参考四轮峰值均约 5.47 cm。续训后最高只到 1.97 cm，平均绝对峰值误差从 5.02 cm 增至 5.11 cm。计划接触共有 38 次状态切换，物理传感器记录的切换从 28 次增至 105 次，其中与同方向参考切换在 ±5 帧内一对一匹配的数量从 7 次增至 18 次。逐帧接触一致率从 59.54% 降至 58.70%。曲线主要呈现近地短促离地，参考的交替抬轮仍缺失。侧向滑移程度需要轮地接触点速度来量化。 [四轮离地高度曲线](../results/m1_wheel_tracking_ar1/wheel_clearance_turns.png) · [配对统计](../results/m1_wheel_tracking_ar1/evaluation_pair.json)

本轮同时启用了轮足奖励与 AR(1) 并追加了 60 分钟训练。配对结果衡量这三项变化的联合效果，各自贡献需要单独的训练对照。

## 复现实验

在仓库根目录执行以下命令。正式训练输出目录必须是新路径。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2

root=logs/m1_multiball
old="$root/teacher_aligned_2048_assist_resume_20261210_140123/teacher.pt"
run="$root/teacher_aligned_wheelpos_ar1_60min"
new="$run/teacher.pt"

taskset -c 0-19 python -u -m supermimic.sugarv2.dynamic_train train \
  --resume "$old" --learning-config configs/m1_supermimic_aligned.yaml \
  --allow-reward-exploration-migration --device cuda:0 --envs 2048 --steps 24 --minutes 60 \
  --checkpoint-every 10 --output "$run" --bank-capacity 500 --attempt-timeout 120 \
  --cpu-ids 0 2 4 6 8 10 12 13 14 15 16 17 --online-workers 1 --worker-cpus 19 --online-attempts 0 \
  --online-seed 410481 --seed 42 --torch-threads 1 \
  --config experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml
```

用相同的 20 场从出生状态运行两份权重。评估关闭探索、RSI 和持球辅助，使用 1400 个 50 Hz 控制步上限和原物理终止逻辑。下列命令生成逐场结果和两份本地诊断轨迹。

```bash
eval_dir=$(mktemp -d "$root/wheelpos_pair.XXXXXXXX")
banks=(--bank "$root/eval_1" --bank "$root/eval_2" --bank "$root/eval_3" --bank "$root/eval_4")
for phase in before after; do
  checkpoint="$old"
  [[ "$phase" == after ]] && checkpoint="$new"
  taskset -c 18 python -m supermimic.sugarv2.dynamic_train evaluate \
    --checkpoint "$checkpoint" "${banks[@]}" --steps 1400 \
    --trajectory "$eval_dir/$phase.npz" --output "$eval_dir/$phase.json"
done
MPLBACKEND=Agg python scripts/compare_m1_dynamic_wheels.py \
  --before "$eval_dir/before.npz" --after "$eval_dir/after.npz" \
  --turns results/m1_wheel_tracking_ar1/turns.json --output-dir "$eval_dir"
```

### 回放

```bash
./scripts/play_m1_dynamic_teacher.sh 1 "$new"
./scripts/play_m1_dynamic_teacher.sh 2 "$new"
./scripts/play_m1_dynamic_teacher.sh 3 "$new"
./scripts/play_m1_dynamic_teacher.sh 4 "$new"

./scripts/play_m1_dynamic_teacher.sh 1 "$old"
./scripts/play_m1_dynamic_teacher.sh 2 "$old"
./scripts/play_m1_dynamic_teacher.sh 3 "$old"
./scripts/play_m1_dynamic_teacher.sh 4 "$old"
```

三个转向窗口取各球数组中参考首抓前累计绝对 yaw 最大的 90 帧窗口，区间右端为开区间。评估从 frame 0 开始。可用 `--reference ID --frame 起始帧 --steps 90` 从窗口首帧的参考状态查看片段，或用 `--frame 0` 复现从出生开始的闭环。

| 球数 | Seed | Reference ID | 起始帧 | 结束帧 |
| ---: | ---: | --- | ---: | ---: |
| 2 | 91201 | `e7eaee7d9066-31e0539b3332-2-0000000000016441` | 94 | 184 |
| 3 | 91305 | `e7eaee7d9066-31e0539b3332-3-00000000000164a9` | 86 | 176 |
| 4 | 91402 | `e7eaee7d9066-6e7213b7f572-4-000000000001650a` | 89 | 179 |

回放 NPZ 继续保留原观测、动作及 `qpos`，并追加步后状态、打分 reference frame、实际和参考 base-frame 轮心、圆柱离地净空、yaw、yaw rate 和 MuJoCo 轮地接触传感器输出。净空从轮地平面到碰撞圆柱最低点，使用实际半径 0.0975 m、半宽 0.0235 m、轮轴倾斜和 ±0.007 m 轴向几何偏置。小幅负值对应接触时引擎允许的几何穿透。参考接触来自导出轨迹的计划支撑 mask，实际接触来自 UniSim 桥接的 MuJoCo contact sensor。 [诊断](../src/supermimic/sugarv2/dynamic_policy_trace.py) · [固定窗口](../results/m1_wheel_tracking_ar1/turns.json)

## 文件与版本

- 正式训练代码提交为 `41a9ed4b5fc0174246a553530373eb1955318027`，起始分支 HEAD 为 `90a5b26cf93b4a360a57265cedd8a0964d12a5df`。
- 算法和采样改动位于 `configs/m1_supermimic_aligned.yaml`、`dynamic_wheels.py`、`dynamic_reference.py`、`dynamic_learning.py`、`dynamic_exploration.py`、`dynamic_train.py` 和 `tools/ball_collection/kinematics.py`。
- 接触与评估改动位于 `dynamic_policy_trace.py`、`dynamic_unilab.py`、`interaction_reference.py`、`interaction_unilab.py` 和 `scripts/compare_m1_dynamic_wheels.py`。回归测试位于 `tests/test_m1_supermimic_alignment.py`。
- 关键数据及图归档在 `results/m1_wheel_tracking_ar1/`。Checkpoint、完整训练日志、逐帧 NPZ 和在线生成运动保存在本机 `logs/m1_multiball/`。
