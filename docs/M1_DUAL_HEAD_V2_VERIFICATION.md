# M1 双头 Teacher v2 整改与验证

整改范围来自 [5832134 审计报告](M1_DUAL_HEAD_IMPLEMENTATION_AUDIT_5832134.md)。v2 保留 23 维运动残差、18 维近似总前馈和 24 路 MuJoCo 控制。新缓存保存物理限幅前的补偿量，执行使用 ±0.97 锚点后加反馈和残差，再合成等效位置并统一裁剪。两次冻结等待读取下一参考帧，篮框朝向等待使用当前帧并清零轮速基值。

## 验证结果

| 检查 | 结果 |
|---|---|
| 固定 20 场，A 表、完整出生、无辅助 | 双指 16，抬升 16，连续持球两秒 14，跌倒 0 |
| 旧随机 40 场，同口径 | 双指 33，抬升 31，连续持球两秒 24，跌倒 0 |
| 固定 20 场，零前馈、同名义控制 | 双指 0，抬升 0，连续持球两秒 0，跌倒 0 |
| 同状态旧标定命令对拍 | 60 场前缀共 35,974 个控制点，归一化命令最大绝对差 1.19×10⁻⁷ |
| 模型支撑位 | 固定集 100,925 帧，独立 FK 与标注表一致 |
| 独立力项对拍 | 24 个参考初始状态，每个 10 个控制周期，每周期 4 子步。执行器力与广义力最大差 3.07×10⁻¹²，位置最大差 2.90×10⁻¹⁴，速度最大差 1.43×10⁻¹² |
| CPU 启动、换球与恢复 | PICK、PLACE 五项条件通过，双球换球保持物理状态。短采集通过 Replay 对账，恢复时 Actor 更新数仍为零 |
| 历史 v3 checkpoint | CPU 回放入口可加载并执行 |
| 监督 | 真实 C1 采集、布局切分、短监督拟合和无 A 表的学习力矩回放通过入口校验 |
| 自动回归 | 双头执行、动态多球和 SuperMimic 对齐共 43 项通过 |

和历史归档按引用 ID 对比，60 场的双指、抬升、连续持球两秒和跌倒标记全部一致。同状态对拍使用首球前缀，在参考根位置与航向上施加小偏差，给新旧控制器相同状态。旧探针在首球两秒、换球或终止时停止。上述数字可以用于抓取基准回归。连续五秒、运输和全场留篮需按相同预算单独评估。学习力矩回放仅验证加载与执行，监督阶段的任务门槛及正式 RL 收益仍待测量。

## 标注与基准评估

在仓库根目录使用安装了 MuJoCo、Torch 与 UniLab 的 Python。以下命令使用单球评估目录作为示例。配对时在两侧传入相同的全部目录。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

m1_source=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/teacher.pt
m1_cache=logs/m1_dual_head_prior_cache
m1_config=configs/m1_supermimic_dual_head.yaml
m1_output=$(mktemp -d)
m1_eval_bank=logs/m1_multiball/eval_1

python scripts/annotate_m1_dynamics.py \
  --scene logs/m1_unilab_physics_benchmark/scene/scene.xml \
  --action-definition "$m1_source" --index "$m1_eval_bank" --output "$m1_cache"

for source in none table_a; do
  python -m supermimic.sugarv2.dynamic_train evaluate \
    --checkpoint "$m1_source" --learning-config "$m1_config" \
    --dual-baseline "$source" --prior-cache-dir "$m1_cache" --bank "$m1_eval_bank" \
    --first-ball --output "$m1_output/$source.json" --trajectory "$m1_output/$source.npz"
done
```

标注训练集时可用 `--bank-from-checkpoint "$m1_source"` 读取清单和坐标。`--limit-refs` 只限制处理条数。缓存按标注版本、控制坐标和参考内容寻址，旧版缓存需重新生成。若用 #357 全库训练，容量至少为 1,000。小库可用训练选项 `--action-definition "$m1_source"` 沿用同一控制坐标，评估仍要求布局隔离。

## 监督与后续训练

给 C1 评估增加 `--supervision /path/examples.npz` 即可保存步前条件、相位和力矩标签。分开收集每组物理场景和 RSI 片段时，可重复用 `--frame` 指定首抓前起点，并保存不同的分片。监督命令如下。

```bash
python -m supermimic.sugarv2.dynamic_supervision \
  --examples /path/examples.npz /path/rsi-examples.npz \
  --output /path/supervised.pt --device cpu
```

用 `evaluate --supervised-checkpoint /path/supervised.pt --learning-config "$m1_config"` 读取监督权重，并用 `--checkpoint "$m1_source"` 提供场景和冻结坐标。默认执行学习力矩。使用 `--prior-source none` 清零力矩，或用 `--prior-source table_a` 换回已标注的 A 表，分别评估同一运动头。学习模式从名义几何计算支撑位，运行时无需力矩表。

新训练用 `--init-supervised /path/supervised.pt` 导入 Actor，优化器重新初始化。E0 采用 `table_a`，E1 和 E2 采用 `learned`。三组使用同一监督快照并设置 `freeze_backbone: true`。E0 和 E1 关闭 `update_torque`，E2 启用它。若要分组探索，将旧 `std` 设为 0 并设置 `action_std: [0.015, 0.03, 0.015, 0.04]`。

传入布局独立的 C1 轨迹 `--wm-validation-trajectory /path/development.npz` 后，训练会评估 1/4/8 步双指预测、首触与脱离、物理扰动的响应方向和增益。数据覆盖不足时会继续预热 WM，Actor 保持锁定。通过后，先在真实回放和冻结策略的想象回放上拟合 Critic，再允许 Actor 更新。恢复从空 Replay 开始，重新计本次预热。需要复查时可以用 `validate-wm --trajectory /path/development.npz` 输出同口径报告。轨迹记录步前状态、命令帧、门控、执行分解和步后评分帧，物理扰动诊断另报采样的驱动力限幅率。
