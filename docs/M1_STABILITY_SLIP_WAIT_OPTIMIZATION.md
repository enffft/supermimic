# CoMotive M1 底盘稳定性、轮轴滑移与抓取等待

## 本轮训练目标

从第 483 块、第 2,318 个学习周期、累计 23,740,416 个控制步的 checkpoint 续训。此前独立评估在闭爪时的四轮接地率为 36.1%，闭爪后一秒轮心位置 RMSE 为 15.21 cm，19/20 场在 grasp_end 超时。训练保留 500 条参考、原动作语义、AR(1) 和既有交互奖励。 [起点报告](M1_INTERACTION_ADAPTIVE_TRACKING.md) · [抓取姿态审计](M1_GRASP_POSTURE_AUDIT.md)

## 奖励和时钟

旧 XYZ 和四元数联合项换成四个独立跟踪项。平面位置的权重与尺度为 1.0、0.24 m，机身高度为 1.0、0.05 m，机身倾斜为 1.0、0.15，yaw 为 0.6、0.20 rad。各项按相应平方误差除以尺度平方指数衰减。倾斜误差取实际和参考在各自完整机身系中投影的单位重力方向之差，yaw 差规约至 ±π。四项都以当前参考帧为目标，包括抓取时正常的前倾和下蹲。正奖励理论上界为 28.8，gamma=0.99 时价值上界为 2880。 [奖励](../src/supermimic/sugarv2/dynamic_reference.py) · [上界](../src/supermimic/sugarv2/dynamic_learning.py)

轮心速度通过解析 FK 和解析时间导数计算。用轮轴 $a$ 的水平单位投影 $n$ 度量侧滑。轮心到轮地支撑点的水平分量与 $n$ 平行，因此它与任意角速度的叉积在 $n$ 上投影为零。支撑点垂直分量 $r_z$ 对侧滑的贡献为 $r_z(\omega_y n_x-\omega_x n_y)$，其中角速度包括根转动和 ABAD。HIP、KNEE 与轮自身自转贡献沿 $a$，其对侧滑的投影同样为零。圆柱半径、半宽、带符号轴向偏置从实际 MJCF 一次加载。接近水平时使用与生成器相同的 0.0035 轴向插值选取支撑点，离地净空按圆柱最低点计算。 [FK、几何与侧滑](../src/supermimic/sugarv2/dynamic_wheels.py) · [生成器](../tools/ball_collection/contact_planner.py)

$$
c_i=\operatorname{sigmoid}\!\left(\frac{0.003-h_i}{0.003}\right),\qquad
r_{\mathrm{slip}}=-\frac{0.5}{4}\sum_i \operatorname{stopgrad}(c_i)
            \left(\frac{v_{\mathrm{lat},i}}{0.15}\right)^2.
$$

真实采样和 imagination 共用上述接触点模型与软接地权重。实测轮地接触由 MuJoCo 传感器提供，仅用于校验和统计。训练日志分开记录全部轮帧、真实接地、转向接地和闭爪接地的滑移。诊断滑移是以物理步后关节状态算出的轮胎支撑点速度，法向接触标签由物理传感器给出。 [评估轨迹](../src/supermimic/sugarv2/dynamic_policy_trace.py)

grasp_end 等待阈值从 150 增至 250 步。共享奖励用本步结算后的 grasp_end WAIT 计数计算 $-0.5\cdot N_{\rm wait}\cdot0.02$，从等待的第一个物理步开始，最后一个超时步为 −2.5。首次到达边界计数为零，满足接触条件恢复时钟的步计数清零。safe_lift 和投放继续沿用既有超时。Actor 和 Critic 可从冻结参考、状态与 HOLD 资格读取相关上下文，输入中没有累计等待时长，等待计数本身不参与梯度。学习通过接触相关收益、预测动力学和价值目标间接利用这一代价。 [任务和训练入口](../src/supermimic/sugarv2/dynamic_train.py)

## 训练前验证

MuJoCo 实际 XML 的前后轮碰撞体半径为 0.0975 m、半宽 0.0235 m、轴向偏置 ±0.007 m。在静止、滚动、横拖、原地转向、倾斜、单腿摆动、抓取下蹲和非零轮速构型中，用同一世界支撑点的 MuJoCo 解析 Jacobian 对比可微速度，最大差约 $3.4\times10^{-9}$ m/s。与生成器速度函数的最大差同量级。与 MuJoCo 圆柱最低点净空的最大差约 $9.8\times10^{-9}$ m。另核对独立库 348,656 个导出的接地轮帧，和生成器保存的 lateral_slip_residual 相差约 $7.7\times10^{-6}$ m/s RMS。CPU/CUDA 一致性、软门控梯度隔离、通过 WM 向 Actor 的侧滑梯度和 250 步等待边界均通过测试。 [预检数据](../results/m1_stability_slip_wait/preflight.json) · [回归测试](../tests/test_m1_supermimic_alignment.py)

第 483 块独立基线的软门控在真实接地轮帧均值为 0.792，无接触轮帧为 0.320。取 0.5 作二值诊断，和实际接触一致率为 97.1%。三固定转向窗口的接地侧滑 RMS 为 0.0911 m/s，直行参考支撑段为 0.0114 m/s，全程为 0.0483 m/s。该基线在任何新训练开始前测量。 [基线滑移与软门控](../results/m1_stability_slip_wait/clock_ab.json)

### 第 483 块时钟对照

同一旧权重、同一出生状态、同一速度和夹爪映射。两组使用同一批 20 个场景，关闭探索、RSI 和持球辅助。B 组仅关闭 grasp_end 冻结，保留原有真实抓取门槛和后续任务逻辑。到达 grasp_end 为止的物理轨迹逐位相同。

| 指标 | A 启用原 3 秒冻结 | B 关闭冻结 |
| --- | ---: | ---: |
| 闭爪阶段四轮同时接地 | 36.1% | 36.1% |
| 闭爪阶段机身高 / 横滚 RMS | 37.28 cm / 5.56° | 37.28 cm / 5.56° |
| 闭爪后 1 秒四轮同时接地 | 96.7% | 97.5% |
| 闭爪后 1 秒机身高度 | 37.40 cm | 36.92 cm |
| 闭爪后 1 秒横滚 RMS | 6.94° | 6.59° |
| 闭爪后 1 秒轮心 RMSE | 15.21 cm | 14.25 cm |
| 闭爪后 1 秒接地侧滑 RMS | 0.0374 m/s | 0.0319 m/s |
| 双指触球 / 真抓 / 投放 | 11 / 0 / 0 | 11 / 0 / 0 |

关闭冻结对后续一秒的支撑有小幅影响，闭爪时的异常姿态在冻结前已经存在。该对照仅改变部署时的执行时钟，训练行为与收敛的因果贡献需要另做训练对照。 [配对逐项统计](../results/m1_stability_slip_wait/clock_ab.json)

### 迁移和预检运行

使用 --allow-stability-migration 从 interaction v3 权重升级。零更新迁移逐位校验了 Actor（含夹爪行）、Encoder、WM、Critic 和三套优化器，以及 Replay credit、预热完成标志和累计计数。动作、物理场景及 500 条参考路径与顺序一致。默认回放第 483 块重现原评估的逐帧物理状态、参考时钟和接触。32 环境 CPU 及 2,048 环境有界 CUDA smoke 覆盖了完整更新。两者数据保存在独立目录，正式运行从第 483 块原 checkpoint 恢复。 [预检记录](../results/m1_stability_slip_wait/preflight.json)

## 正式续训与回放

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2

root=logs/m1_multiball
old="$root/teacher_aligned_interaction_residual_60min/teacher.pt"
run="$root/teacher_aligned_stability_slip_wait_60min"
new="$run/teacher.pt"

taskset -c 0-19 python -u -m supermimic.sugarv2.dynamic_train train \
  --resume "$old" --learning-config configs/m1_supermimic_stability_aligned.yaml \
  --allow-stability-migration --device cuda:0 --envs 2048 --steps 24 --minutes 60 \
  --checkpoint-every 10 --output "$run" --bank-capacity 500 --attempt-timeout 120 \
  --cpu-ids 0 2 4 6 8 10 12 13 14 15 16 17 --online-workers 1 --worker-cpus 19 \
  --online-attempts 0 --online-seed 410512 --seed 42 --torch-threads 1 \
  --config experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml

./scripts/play_m1_dynamic_teacher.sh 1 "$new"
./scripts/play_m1_dynamic_teacher.sh 2 "$new"
./scripts/play_m1_dynamic_teacher.sh 3 "$new"
./scripts/play_m1_dynamic_teacher.sh 4 "$new"
```

训练继承 checkpoint 的 assist_hold 设置。正式评估使用相同 20 场出生状态并关闭持球辅助，另选取一个有代表性的周期 checkpoint 补测。报告的训练后统计在评估完成后归档。本轮同时调整三组机制并追加 60 分钟，因此配对对照衡量联合效果。

## 归档

先保留预检和时钟对照的 JSON 文件。完整 checkpoint、日志、评估轨迹和 Motion Bank 留在本机 logs/m1_multiball。 [结果目录](../results/m1_stability_slip_wait/)
