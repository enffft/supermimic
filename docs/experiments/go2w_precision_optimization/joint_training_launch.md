# Go2W Blind 105k → 135k 联合续训排程

北京时间 **2026-12-16 05:30** 由本机 `atd` 触发，任务编号 `36`，独立 tmux session `go2w-joint-20261216-0530`。排程入口会检查 GPU 0 的 compute 进程和原始 Release SHA-256。机器上已有 02:00 的另一项 GPU 作业。05:30 如仍占 GPU，启动检查会保留阻塞日志并退出。

训练使用固定代码提交 `dbaa1793900bec1b28bb51238a4be22f13d7b1cb`。启动代码留在独立 detached worktree。正式输出目录在启动时创建，排程提交时进程尚无 PID。独立验收程序在训练开始后读取首 100 次有效 Actor 更新、学习率、WM/Critic/Target Critic 计数、自适应采样、显存及吞吐，并写入 `startup_status.json`。隔离全量基准已完成 120 次有效更新，正式启动将从原始 Release 重建状态。

## 训练位置与时程

- 初始化权重 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/release/structured_pretrained/model.pt`
- 输出目录 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/structured_precision_joint_20261216T053000_seed0/`
- 输出包括 `resolved_config.json`、`metrics.jsonl`、`profile.json`、`training.stdout.log`、`training.stderr.log`、`checkpoint_manifest.json` 和启动验收状态。控制目录另外保存命令、排程日志和训练 PID。
- 内部从 6300 恢复，先重建 Replay 300 轮。随后做 30,000 次有效 Actor optimizer 更新。Actor 在第 1 次有效更新开始用 `3e-8`，第 1000 次达到 `3e-5`，维持至第 8000 次，再按余弦到第 30000 次的 `6e-6`。WM 和 Critic 为 `1e-4`。
- 有效计数只在 Actor optimizer.step 成功后推进。遇到连续 3 次或累计超过 10 次 Actor 拒绝则退出，保留非有限梯度诊断。基准成功写出 50、100 和结束点 120 的逻辑编号，正式间隔为 5,000。
- 根据 3,070 真实 transitions/s，以及同机测得的 Replay warmup 和首轮编译耗时，05:30 如期开跑预计约 11:06 完成。

| 本轮有效 Actor 更新 | 逻辑 Actor 轮数 | 无拒绝更新时的内部编号及文件 |
|---:|---:|---|
| 5,000 | 110,000 | `model_11600.pt` |
| 10,000 | 115,000 | `model_16600.pt` |
| 15,000 | 120,000 | `model_21600.pt` |
| 20,000 | 125,000 | `model_26600.pt` |
| 25,000 | 130,000 | `model_31600.pt` |
| 30,000 | 135,000 | `model_36600.pt` |

## 查看与停止

```bash
artifact=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
control="$artifact/training/.structured_precision_joint_20261216T053000_seed0_launch"
run="$artifact/training/structured_precision_joint_20261216T053000_seed0"
atq
tail -F "$control/schedule.log" "$control/training.stdout.log" "$control/training.stderr.log"
cat "$run/startup_status.json"
cat "$control/training.pid"
tmux has-session -t go2w-joint-20261216-0530
```

启动前用 `atrm 36` 取消排程。确认会话已启动后，可用 `kill -INT "$(cat "$control/training.pid")"` 停止。已成功保存的 checkpoint 及 manifest 使用原子替换。

排程实际执行命令保存在 `"$control/command.json"`，入口和环境变量保存在 `"$control/train.sh"`。完整参数如下。

```bash
artifact=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
control="$artifact/training/.structured_precision_joint_20261216T053000_seed0_launch"
run="$artifact/training/structured_precision_joint_20261216T053000_seed0"
tools="$control/code/tools/go2w_reference"
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 \
  "$artifact/venv/bin/python" -u "$tools/train.py" \
  --reference /home/yifeiy/ws_go2_unilab/go2w-supermimic-reference --aligned \
  --config "$tools/joint_training_config.json" \
  --optimization-config "$tools/precision_optimization_config.json" \
  --execution queued --precision fp32 --imagination compiled \
  --profile "$run/profile.json" --profile-every 50 --profile-stages \
  --profile-snapshot-iteration 425 -- \
  --resume "$artifact/release/structured_pretrained/model.pt" --output "$run"
```

[排程记录与命令](data/joint_launch_manifest.json) · [性能和梯度验收](training_acceleration_report.md)
