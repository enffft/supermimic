# Training report

## Initial V9 integration validation

The complete V9 chain passed in the `supermimic` runtime environment using the pinned upstream checkout and the existing 431-clip bank.

- Four-environment full-chain short test. 153 WM optimizer steps, 11 Estimator updates, 11 H32 imagination calls, 11 Actor updates, 11 Critic updates, and 11 Target Critic updates. The run saved `model_80.pt` and `model_160.pt`.
- Checkpoint restore. `model_80.pt` loaded successfully and the resumed run completed physical step 81 with the restored V9 network and Estimator states.
- 2,048-environment full-batch short test. 612 WM optimizer steps, 11 Estimator updates, 11 H32 imagination calls, 11 Actor updates, 44 Critic minibatch updates, and 11 Target Critic updates. Fixed-shape compiled WM, compiled Critic loss, compiled lambda returns, FP32, queued execution, 4,096 imagination batch, 1,024 micro-batch, and H32 were all active.

The machine is an RTX 4070 SUPER with CUDA driver 12.2. MuJoCo-Warp reported solver and line-search iteration warnings during the 2,048-environment smoke under random early physical transitions. The run completed without numerical recovery skips. These warnings are recorded as a physical-solver observation and were not hidden by changing reward or quality thresholds.

## Reward correction and validation

The original formal run completed 45,000 iterations on December 25. It used world-frame reference velocities and wheel centers, mismatched SE(2) origins in imagination, applied a sigmoid to measured contact flags and started RSI at frame zero. The original formal output directory, including its logs and checkpoint files, was deleted at the user's request.

The corrected revision passed three regression tests covering a fully matching state, invariance to global XY translation and yaw rotation, and zero pose error across H32 starting from an interior frame and crossing ±π. The maximum absolute difference between transformed bank wheel centers and V9 forward kinematics was 3.58 × 10⁻⁷ m across 142,731 reference frames.

The GPU test used 12 environments, 32 H32 seeds per update and micro-batches of 16. It completed 12 World Model updates, three Estimator and Actor updates each, 60 Critic minibatch updates and three Target Critic updates. The Actor gradient norm was 0.15745. The test saved `model_3.pt`. See the [validation summary](data/reference_reward_fix_validation.json).

Run the three regression tests from the repository root.

```bash
python tools/go2w_reference/test_reference_tracking.py --reference ../go2w-supermimic-reference -v
```

Reproduce the GPU check with the formal launcher command in the [README](README.md), using `tools/go2w_reference/precision_optimization_config.json` for the optimization configuration, a fresh output path and the following overrides after `--`.

```bash
--num-envs 12 --iterations 3 --replay-prefill-steps 149 --warmup 0 \
--wm-batch 32 --wm-micro-batch 32 --imag-batch 32 --imag-micro-batch 16 \
--log-interval 1 --output /path/to/new/smoke
```

The corrected run was stopped at the user’s request. The latest run state is recorded in the [launch record](data/formal_launch.json).

## Huber 版完整链路验证

回归测试保留了历史指数奖励的坐标系、SE(2) 原点及 H32 相位检查。新增测试覆盖侧移和错误纵向速度梯度、参考正常结束的时间掩码、末帧的零 bootstrap 及不同长度的 RSI 剩余时间。五项测试均通过。

| GPU 测试 | 环境 | WM 批次 | 想象批次 / 微批 | WM / Estimator / Actor / Critic 更新 | 跳过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 小环境完整链路 | 32 | 64 | 64 / 16 | 16 / 4 / 4 / 80 | 0 |
| 完整 V9 规模 | 2,048 | 2,048 | 4,096 / 1,024 | 24 / 6 / 6 / 120 | 0 |
| 增加 WM 样本覆盖日志后复核 | 2,048 | 2,048 | 4,096 / 1,024 | 12 / 3 / 3 / 60 | 0 |

运行使用 FP32、queued、fixed-shape compiled WM、compiled imagination、Critic loss、lambda returns 和 Estimator。2048 环境完整验证第一个统计区间记录 185 次正常参考结束，实际零速命令约占 22.4%。此窗口含有为工程验证而预填的 155 个物理步。MuJoCo-Warp 在随机策略阶段仍报告部分求解器与线搜索上限告警；三组完整链路测试均保存了可加载的 checkpoint。[GPU 验证数据](data/huber_gpu_validation.json)

### 复现

在仓库根目录使用此前已配置的 MJLab GPU Python 环境，保留已生成的 `data/go2w_motion_bank`。Phase A 正式短训命令如下。`RUN_ROOT` 是已存在的产物父目录，`RUN_ROOT/checkpoints` 由训练入口创建。此配置使用全随机网络、300 轮采集预热、3,300 个总迭代，保存轮数计划为 1,300、2,300、3,300。

```bash
PYTHONPATH=tools/go2w_reference python -u tools/go2w_reference/train.py \
  --reference ../go2w-supermimic-reference --aligned \
  --config tools/go2w_reference/v9_reference_huber_training_config.json \
  --optimization-config tools/go2w_reference/precision_post_training_config.json \
  --motion-estimation-config tools/go2w_reference/motion_estimation_config.json \
  --profile "$RUN_ROOT/profile.json" --profile-every 0 \
  --execution queued --precision fp32 --compile-learning imagination \
  -- --reference-stage A --output "$RUN_ROOT/checkpoints"
```

完整批次工程验证使用同一命令，在底层参数中附加 `--iterations 6 --replay-prefill-steps 154 --warmup 0 --save-interval 6 --log-interval 1`。小环境版本另外覆盖 `--num-envs 32 --wm-batch 64 --wm-micro-batch 64 --imag-batch 64 --imag-micro-batch 16 --iterations 4 --save-interval 4`。两个短测都需要独立的输出路径。

```bash
python tools/go2w_reference/test_reference_tracking.py --reference ../go2w-supermimic-reference -v
```

### Phase A 正式短训结果

从零启动的短训耗时 **45 分 57 秒**，完成 3,300 轮和 3,000 次有效 Actor 更新，跳过更新 0 次。累计采集 6,758,400 个物理 transition，完成 13,172 次 WM、3,151 次 Estimator、60,000 次 Critic minibatch 和 3,000 次 Target Critic 更新。三个保存点均完成独立站姿评测。[训练汇总及权重哈希](data/huber_run_summary.json) · [训练曲线数据](data/huber_training_curve.csv) · [训练曲线图](media/huber_training_curve.png)

| 样本来源 | 前后 | 侧移 | 偏航 | 站立 | 零速命令 | 对角双轮支撑 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 有效物理 transition | 25.4% | 32.6% | 32.3% | 9.6% | 18.8% | 2.33% |
| WM 有效监督帧 | 23.2% | 30.2% | 35.3% | 11.3% | 26.9% | 3.00% |
| Actor imagination 起点 | 22.3% | 34.5% | 34.4% | 8.8% |  |  |

类别列按参考 ID 归类，含各片段自身的零速时段。有效物理帧对应的参考对角支撑占比为 40.9%。总计 22,194 次正常参考结束，最后 1,000 轮记录 8,034 次正常结束，期间无跌倒、严重碰撞或数值异常。最后一个区间的平均结束时长 5.21 秒，实际 RSI 比例 34.6%。动态训练数据已进入 Replay，物理对角支撑的覆盖仍远低于参考。

第 3,000 次 Actor 更新的主目标、加权正则、加权镜像梯度范数分别为 0.1276、0.0287、0.0111。主目标包含跟踪、失败惩罚和 Critic 估值。镜像梯度与主目标的范数比在抽查点最高约 0.48，末次为 0.087。闭环评测中，任一髋关节的动作达到 `|a| ≥ 0.99` 的比例均为零。Phase A 限于本次短训，未继续提高速度课程。[闭环评测和 WM 扰动检查](evaluation_report.md)
