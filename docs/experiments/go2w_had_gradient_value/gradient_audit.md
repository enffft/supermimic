# Go2W HAD 梯度审计

## 求解器迭代

使用 `model_21673.pt`、训练箱体地面和已有 50 Hz 控制映射。正向记录来自原版 MJLab，HAD 重放使用同一份初始物理状态、warmstart、外力及逐子步控制量。线搜索上限固定为 20。四个场景依次是站立、`vy=+0.05 m/s` 浅卸载、`+0.40 m/s` 对角运动和 `+0.05 m/s` 专家 RSI。对角运动的 32 帧内覆盖 22 帧实际对角支撑、8 次卸载事件和 8 次着地事件。浅卸载也覆盖了接触变化。计数以 50 Hz 相邻记录中的至少一个轮接触标记改变为准。[历史物理契约](../go2w_had_reference_tracking/migration_validation.md)

| Newton 上限 | 浅卸载达到上限 | 专家 RSI 达到上限 | 对角运动线搜索告警子步 | 浅卸载方向余弦 H4 / H8 / H16 / H32 |
| ---: | ---: | ---: | ---: | --- |
| 10 | 1.56% | 3.13% | 2.34% | 1.000 / 0.035 / −0.204 / 0.318 |
| 20 | 0% | 0% | 2.34% | 1.000 / 0.035 / −0.023 / 0.082 |
| 50 | 0% | 0% | 2.34% | 1.000 / 0.049 / −0.141 / 0.374 |

方向余弦比较 heading-aligned `vy` 对动作扰动的响应，使用 8 个方向和中心差分 `ε=0.003`。同一份结果也包含 `0.001`、`0.01`，以及轮速、前轮离地高度和关节跟踪误差。有限差分随步长变化明显，因此表中余弦只适用于该组方向和差分尺度。线搜索比例是记录中触发 Warp `LS_ITERATIONS` 位的物理子步比例。[完整数据](data/solver_audit.json)

记录归一化力平衡残差 `||M qacc − qfrc_smooth − qfrc_constraint||₂ / max(1, ||qfrc_smooth||₂ + ||qfrc_constraint||₂)`。10 次配置下，浅卸载、对角运动和专家 RSI 的峰值分别约为 `2.66e−4`、`4.72e−4` 和 `5.24e−4`。提高上限消除了本批次的 Newton 上限命中，浅卸载的长时域方向一致性没有稳定改善。相对 10 次配置，专家 RSI 在两种更高上限下的 H32 广义位置最大分量差约 `0.008`，其中各分量的单位由 MuJoCo 广义坐标定义。小批同次运行内观测的每控制步耗时约 14–15 ms，适用于该诊断执行方式。正式训练保留 10 次 Newton 和 20 次线搜索。[求解器审计程序](../../../tools/go2w_reference/validate_had_physics.py)

## 真实 Replay 与安全梯度

分项探针从 2048 环境的真实 Replay 批次中取样。在 `|vy|=0.04–0.10 m/s` 内按方向以及实际四轮、对角和其他接触状态分组，每组最多取 4 条。记录机身速度与 SE(2)、轮腿跟踪、末端价值、动作正则以及显式失败惩罚的参数梯度范数和余弦。相位提示、观测历史、Estimator 状态、折扣和失败门控走实际训练路径。差分对照固定名义相位、存活门控和分段边界，用于比较截断代理目标的导数。[诊断实现](../../../tools/go2w_reference/had_training.py)

| 反传长度 | 机身 / 轮腿 / 末端价值梯度范数 | 机身–轮腿余弦 | 机身–末端价值余弦 | 轮腿–末端价值余弦 | Actor 有限差分余弦 `ε=.001 / .003 / .01` |
| --- | --- | ---: | ---: | ---: | --- |
| H32 | 0.302 / 0.253 / 0.180 | −0.160 | +0.096 | −0.055 | 0.282 / 0.534 / −0.428 |
| H16 | 0.261 / 0.182 / 0.117 | −0.376 | +0.138 | −0.413 | −0.281 / −0.082 / 0.796 |
| H8 | 0.260 / 0.200 / 0.063 | +0.032 | −0.145 | −0.713 | 0.616 / 0.566 / 0.892 |
| H4 | 0.212 / 0.164 / 0.030 | +0.098 | +0.105 | −0.451 | 0.058 / 0.829 / 0.888 |

24 个样本的汇总掩盖了个别接触组。H32 的机身–轮腿余弦在负向实际对角支撑起点为 `+0.834`，在负向四轮支撑起点为 `−0.424`，在正向对角支撑起点为 `−0.226`。H8 的末端价值范数缩小，轮腿–末端价值余弦变得更负。上述数据只能说明本批局部梯度的关系，支持继续检验共享价值与速度目标的协调性。H4/H8 在 `ε=.01` 的 Actor 方向更一致，但仍受差分步长及物理前向重复性影响。[各方向、接触组和正则梯度](data/replay_gradient_audit.json)

重复同一个无截断 H32，最大广义速度差为 `0.824`，最大腿关节位置差为 `0.0111 rad`，部分环境在第 1 个控制步已经出现差异。相对名义 H32，另一次无截断 H32 的最大广义速度差为 `1.268`，选中的参考起点最大相差 1 帧。分段版本出现了同量级的差异。终端价值与最后一段轮腿损失跨分段的动作梯度均为零，每段都贡献了非零动作梯度。固定轨迹代价与梯度截断回归通过，真实 Replay 的前向一致性和方向导数验收仍未通过。[重复前向和分段结果](data/replay_gradient_audit.json)

### 接触和约束排序

额外用 24 个真实 Replay 起点，固定观测扰动、初始状态和 Actor，分别打开 Warp 的接触排序 `CONTACTS`、接触和约束排序 `CONTACTS|CONSTRAINT`，以及包含确定性原子归约的 `ALL`。试验仅修改诊断工作区的执行选项，保留 10 次 Newton 和 20 次线搜索。默认设置为 `NONE`。

| Warp 模式 | 同模式两次 H32 最大广义速度差 | 最大匹配相位差 | 与默认模式首个 H32 最大广义速度差 |
| --- | ---: | ---: | ---: |
| `NONE` | 1.405 | 1 帧 | — |
| `CONTACTS` | 0.829 | 0 帧 | 0.938 |
| `CONTACTS\|CONSTRAINT` | 0 | 0 帧 | 0.938 |
| `ALL` | 0 | 0 帧 | 0.936 |

`CONTACTS|CONSTRAINT` 在这批次的两次前向中使物理状态、Actor 动作、选相和 Critic 输入逐位相同。默认前向的重复性问题在这组样本中需要稳定约束行顺序才能消除。稳定排序与默认求解路径仍有数值差异，默认训练设置未改。[确定性对拍](data/replay_repeat_audit.json)

第二批 24 个 Replay 起点复现了这一结果。在稳定排序下，H4、H8 和 H16 相对 H32 的物理状态、动作、参考相位、标量损失和 Critic 目标均逐位相同。H16 的 Critic 输入最大差为 `3.73e−9`。这组测试隔离了 Warp 前向变异，验证了分段代码没有改变轨迹前向值。[稳定排序下的分段对拍](data/stable_segment_parity.json)

将稳定排序的 HAD 物理前向与原版 MJLab 的同一组固定控制比较，H32 的最大机身位置差约 `1.35 mm`，全关节位置最大分量差 `0.0118 rad`，专家 RSI 的广义速度最大分量差 `1.025`。浅卸载 `vy` 的 H1/H4 动作方向余弦在 `ε=.003` 均接近 1。这是固定控制的专项对拍，仍需配合实际 Actor 轨迹及接触一致性判断是否可作为训练后端。[稳定排序求解器探针](data/stable_solver_audit.json)

WM 的严重碰撞概率来自可微的分类输出。HAD 先用真实传感器阈值产生硬碰撞标志，再把它作为存活乘子。硬接触判断对动作无连续梯度，发生严重碰撞后该乘子也会屏蔽软倾倒梯度。未发生硬碰撞时，原有软倾倒项仍可对连续状态反传。两者都保留显式失败代价与有效帧门控。HAD 中的缺项是对硬碰撞发生本身的局部梯度，本轮没有新增奖励以补偿它。[训练侧比较](../../../tools/go2w_reference/had_rollout.patch) · [硬碰撞标志](../../../tools/go2w_reference/had_training.py) · [显式失败项](../../../tools/go2w_reference/reference_tracking.patch)

## 复现

先执行[环境变量和通用命令](training_results.md#复现)，再从仓库根目录运行。

```bash
"$STOCK" tools/go2w_reference/validate_had_physics.py "${COMMON[@]}" --output "$RUN/stock_plus"
"$STOCK" tools/go2w_reference/validate_had_physics.py "${COMMON[@]}" --output "$RUN/stock_minus" --lateral-sign -1
had_python tools/go2w_reference/validate_had_physics.py "${COMMON[@]}" \
  --baseline "$RUN/stock_plus/trajectory.npz" --output "$RUN/newton_sweep" \
  --solver-audit 10 20 50 --observables go2w --horizons 1 4 8 16 32 --directions 8
had_python tools/go2w_reference/validate_had_physics.py "${COMMON[@]}" \
  --baseline "$RUN/stock_plus/trajectory.npz" --output "$RUN/stable_order" \
  --solver-audit 10 --observables go2w --horizons 1 4 --directions 8 --stable-constraints
had_train replay_audit --iterations 22050 --rollout-gradient-audit
had_train repeat_audit --iterations 22050 --rollout-repeat-audit
```
