# Go2W HAD 迁移验收

所有试验加载同一份平地策略 `model_21673.pt`。权重 SHA-256 为 `1d3f94895a8a8254e68ee0222261ade987c59ea0d4b2244059bc4246ac1c41b1`。运动库 manifest SHA-256 为 `58e91b0c3cccaca5678c507e0a5fc39128d6873ba82d519077a55670d78cfcd2`。完整配置、安装来源和物理契约见[实现说明](implementation.md)。

## 原物理路径对拍

从原版 MJLab 记录四类初值、32 步动作和每个子步的执行器控制。包括站立、+0.05 m/s 浅卸载、+0.40 m/s 对角运动和 +0.05 m/s 合法专家 RSI 状态。对拍复用相同 `qpos`、`qvel`、执行器目标、外力、求解器 warmstart 和模拟时间。正式训练中的平地生成器以箱体构造地面，轮地接触为圆柱–箱体。普通策略评测使用平面，因此只测平面会漏掉训练中的接触对。

预设最大机身位置偏差 H1/H8/H32 分别为 0.3 / 2 / 6 mm，同时比较机身角度、速度、关节、轮速及接触。原版重复 H32 最大机身位置偏差 0.027 mm。G1 固定提交在评测平面上四类状态均通过，但在训练箱体的对角工况 H32 最大机身偏差为 23.13 mm。当前 PR 在训练箱体上 12 组对拍全部通过，H32 最大机身位置偏差 0.360 mm，最大关节误差 0.00728 rad。对角工况 H32 的机身位置偏差为 0.052 mm。专家 RSI 工况四轮接触标志有 1/128 项不同，其余工况为零。HAD 的 16 路目标映射与 MJLab 控制量相同，从积分状态恢复 38D canonical state 最大逐元素偏差为 1.8×10⁻⁷。

## 梯度验收与精度边界

在原训练箱体上测 12 个动作方向，保留 0.001、0.003、0.01 三种中心差分步长。使用原 PD/轮速动作映射时，比较 heading-aligned `vy`、左前轮离地高度、左前轮速度和参考关节位置损失。H1 与 H4 在 0.01 步长下所有四工况、四指标的方向余弦分别至少 0.972 和 0.972。原始 MuJoCo 控制量测试延伸到 H8、H16、H32。

长时域敏感性明显更高。H32 浅卸载工况的机身侧向速度方向余弦在三个步长分别为 −0.201、0.551、0.317。H32 V9 闭环 Actor 最后一层四个随机方向，WM 对各自有限差分的方向余弦为 0.9935–0.9991，HAD 为 0.5479–0.7895。小步长有限差分的幅值也有明显变化。该结果支持短时局部伴随，长时域需要额外用真实损失下降来检验。

用完全相同的四个物理起点、H32、初始动作和目标，分别通过 WM 和 HAD 优化动作序列。两侧各执行 3 次 Adam 更新，学习率 0.003，动作限幅 [-1, 1]。使用原版 MJLab 对每组动作重新计算包含 Critic 末端值的相同优化目标。HAD 目标从 −1.56764 降至 −1.57068，下降 0.00304。WM 从 −1.56764 降至 −1.56996，下降 0.00232。此处是四种起点的小样本局部对比，目标下降本身无法说明策略已学会自主换撑。

## 运行链路

- [x] WM 路径通过 16 项参考跟踪回归测试。16 环境实际更新 147 次 WM、4 次 Actor、80 次 Critic 和 5 次 Estimator。
- [x] 最新 V9 checkpoint 完整加载，Actor、Critic、Estimator 训练状态恢复，Actor LR 保持 5.94448×10⁻⁵。
- [x] HAD 在真实训练箱体完成 H1/H8/H32 对拍，12 路腿与 4 路轮控制量通过对照。
- [x] 实测物理初值与 Replay 时间、环境索引对齐，保留原有历史、RSI、Estimator 恢复和相位游标。
- [x] 轮地短时梯度通过专项中心差分。H32 Actor 梯度通过端到端传播，实际优化价值另用原版物理回放验证。
- [x] 16 环境和 2048 环境的工程短测均执行了真实 Actor 与 Critic 更新，保留 WM 权重。2048 环境测试完成 3 次 Actor 更新。
- [x] H32 动作序列按同一目标下降，结果经原版 MJLab 回放确认。
- [x] 机械 H32 在 16、32、64、128 lanes 均完成前后向，无非有限梯度。该测试使用重复快照，完整训练吞吐单独记录。

生产基线中存在部分 Newton 和线搜索上限告警。有限差分中应将短时有稳定方向的结果与跨接触事件的长时结果结合解读。

[原版重复对拍](data/stock_forward_repeat.json) · [G1 固定提交对拍](data/g1_pinned_forward.json) · [当前 PR 对拍](data/pr1535_forward.json) · [H1–H32 方向导数](data/pr1535_gradients.json) · [Go2W 物理指标方向导数](data/go2w_gradient_probe.json) · [Actor 闭环方向导数](data/closed_loop_gradient.json) · [原版模拟器动作重评分](data/action_optimization_stock.json) · [并行度短测](data/had_batch_benchmark.json)

## 复现命令

在[隔离环境](implementation.md#隔离环境)安装后，从 `supermimic-go2w-had` 运行。下面的基线录制使用原版 MJLab 动力学，两个 HAD 探针读取同一物理快照。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
WORKSPACE="$(realpath ..)"
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
HAD="$WORKSPACE/research/go2w_had"
OUT="$(mktemp -d "$WORKSPACE/runs/go2w_had_validation.XXXXXX")"
COMMON=(
  --reference "$WORKSPACE/go2w-supermimic-reference"
  --checkpoint "$WORKSPACE/runs/go2w_mpc_wbc_reference_20261229_formal/checkpoints/model_21673.pt"
  --motion-bank "$WORKSPACE/supermimic-target/data/go2w_motion_bank"
)
"$STOCK" tools/go2w_reference/validate_had_physics.py "${COMMON[@]}" --output "$OUT/stock"
PYTHONPATH="$HAD/pr1535" "$HAD/modern-venv/bin/python" tools/go2w_reference/validate_had_physics.py \
  "${COMMON[@]}" --baseline "$OUT/stock/trajectory.npz" --output "$OUT/pr1535" \
  --gradient-probe --horizons 1 4 8 16 32 --directions 12
PYTHONPATH="$HAD/pr1535" "$HAD/modern-venv/bin/python" tools/go2w_reference/probe_had_actor.py \
  "${COMMON[@]}" --snapshot "$OUT/stock/trajectory.npz" --output "$OUT/actor_gradient.json"
```
