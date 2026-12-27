# Go2W Huber Phase A 闭环评测

2026-12-27 的修复版从零训练 3,300 轮。纵向滚动与双向旋转均出现明确的闭环收敛趋势，侧移仍接近静止。在三个保存点的试验中均未观察到持续的对角支撑交替，Phase A 的轮腿步态目标尚未达成。旧版 45,000 轮结果见[历史失效分析](failure_analysis.md)。

## 协议与保存点

真实 MJLab 平地从普通站姿启动。每个保存点评测 15 个命令，分别运行固定命令和运动库起停包络两种输入，每种重复三次。固定命令保持 10 秒，再切换到零速 2 秒，报告第 2–10 秒稳态。包络按其恒速窗口统计，保留参考的启停过程。Actor 使用现有本体历史、速度命令和 Estimator 输出，关闭观测噪声与 RSI。270 次试验全部完成，期间无跌倒或严重非轮部碰撞。

横向与偏航合计表现最好的保存点是 `model_3300.pt`。排名使用固定命令的平均归一化目标轴误差、平均非目标轴误差和未完成比例之和，速度归一化尺度依次为 `0.30 m/s、0.20 m/s、0.40 rad/s`。[三个保存点对比](data/huber_evaluation_checkpoints.csv) · [逐命令结果](data/huber_evaluation_cases.csv)

```text
/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/flat_reference_tracking_v9_huber_A_scratch.xgT7dN/checkpoints/model_3300.pt
SHA-256 be106b1ab0ab9016af6347f1b085fcecc385ef4d358d4b534ebd6a01cde5e6dd
```

## 最终保存点实测

| 目标 | 固定命令实测目标轴 | 起停包络实测目标轴 |
| --- | --- | --- |
| `vx = −0.30 / +0.30 m/s` | `−0.312 / +0.287 m/s` | `−0.314 / +0.290 m/s` |
| `vy = −0.05 / +0.05 m/s` | `−0.0006 / +0.0006 m/s` | `−0.0030 / +0.0021 m/s` |
| `vy = −0.10 / +0.10 m/s` | `−0.0005 / +0.0002 m/s` | `−0.0031 / +0.0022 m/s` |
| `vy = −0.20 / +0.20 m/s` | `−0.0003 / −0.0003 m/s` | `−0.0023 / +0.0018 m/s` |
| `wz = −0.10 / +0.10 rad/s` | `−0.074 / +0.059 rad/s` | `−0.077 / +0.060 rad/s` |
| `wz = −0.20 / +0.20 rad/s` | `−0.169 / +0.168 rad/s` | `−0.169 / +0.163 rad/s` |
| `wz = −0.40 / +0.40 rad/s` | `−0.381 / +0.366 rad/s` | `−0.375 / +0.362 rad/s` |

- 固定 `wz=−0.40 / +0.40` 时，实际 `vx=−0.033 / −0.007 m/s`，仍有约 `−0.041 / +0.027 m/s` 的横向漂移。正反偏航命令均能起转，纵向跑偏比旧版闭环结果显著下降。
- 固定 `vy` 工况中最大实测轮胎离地约 0.47 mm，包络工况约 3.02 mm。固定偏航与包络偏航的对应峰值约 5.03 和 5.21 mm。对角交替要求每组支撑连续保持至少两个控制步，并且随后切到另一组。两种输入条件下均未达到。
- 零速命令下，固定测试的纵向稳态漂移约 `−0.011 m/s`。短训阶段保留了自主站姿和双向前后滚动，站立精度仍有偏差。

[侧移三栏对比](media/huber_comparison_vy.mp4) · [旋转三栏对比](media/huber_comparison_wz.mp4)

## WM 配对动作扰动

对同一物理初态及上下文施加正负 `0.15` 归一化动作扰动，比较一个 20 ms 控制步后的差分。八对实验覆盖正负侧移和偏航，包括初始站姿与换撑前的安全参考状态。下列差分是正扰动结果减负扰动结果。

| 条件 | MJLab 差分 | WM 差分 |
| --- | ---: | ---: |
| `vy=+0.20`，换撑前，横向速度 | −0.00262 m/s | +0.00952 m/s |
| `vy=−0.20`，换撑前，横向速度 | +0.00262 m/s | −0.00501 m/s |
| `wz=+0.40`，站立，角速度 | −0.09046 rad/s | −0.03459 rad/s |

两种侧移方向在这组换撑前状态的横向响应符号相反。正向侧移的跟踪分差也从 MJLab 的 −0.04990 变为 WM 的 −0.01455。部分轮子在实际接触发生切换时，WM 只预测到较小的概率变化。该探针表明这些初态附近存在动作响应偏差，八个配对样本不足以确定整个训练失败由 WM 单独造成。[逐轮抬升、接触概率与奖励差分](data/huber_wm_probe.json)

## 复现命令

在仓库根目录使用训练时的 MJLab Python 环境。设置 `RUN_ROOT` 为短训产物目录，`EVAL_ROOT` 和 `MEDIA_ROOT` 为本次评测与视频输出目录。

```bash
python tools/go2w_reference/evaluate_reference_tracking.py \
  --reference ../go2w-supermimic-reference \
  --checkpoint "$RUN_ROOT/checkpoints/model_3300.pt" \
  --output "$EVAL_ROOT"

python tools/go2w_reference/probe_reference_dynamics.py \
  --reference ../go2w-supermimic-reference \
  --checkpoint "$RUN_ROOT/checkpoints/model_3300.pt" \
  --output "$RUN_ROOT/wm_probe.json"

PYTHONPATH="$PWD" MUJOCO_GL=egl python tools/go2w_reference/render_reference_tracking.py \
  --visual-model ../go2w-supermimic-reference/go2w_supermimic/robot/model/go2w.xml \
  --evaluation "$EVAL_ROOT" --output "$MEDIA_ROOT"
```
