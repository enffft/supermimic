# Go2W TGI Blind V1 GPU 验证与定时训练

主机上的另一项 Warp 训练退出后，独立验证进程完成了 128 环境三档 smoke、双后端物理验证、1024/2048 环境资源对照和 2048 环境短训。正式训练凭据已生成。五小时正式训练由已注册的 `at` 任务启动，前提是验证凭据齐全且到点时 GPU 与主机资源满足条件。

| 项目 | 值 |
|---|---|
| 工作区 | `/home/yifeiy/ws_go2_unilab/supermimic-go2w-tgi-blind-v1` |
| 分支 | `experiment/go2w-tgi-blind-v1` |
| 审计起点 | `23f864e7294a4d8f729c6c08841c063e0809d63a` |
| 最终实现提交 | `af79d667ffc3ff863176affacc8d08304bdb94c6`。GPU 实测基于 `4ec78ec1ad441726b3df4ab32534c02c4bef1ccf`。正式启动凭据校验报告更新后的提交，源码及运行脚本与实测版本一致。 |
| 任务 ID | `at` **17**，已通过 `atq` 和队列脚本内容确认 |
| 启动时间 | 2026-12-11 04:00:00 北京时间，对应 2026-12-10 20:00:00 UTC。主机 `date` 显示 `CST +0800`。 |
| 时间预算 | 18,000 秒有效训练。预计有效预算在 09:00 前后完成，实际还包括初始化、评测和写盘。 |
| 启动脚本 | [tools/run_go2w_tgi_dec11_0400.sh](../../tools/run_go2w_tgi_dec11_0400.sh) |
| 训练输出 | `logs/tgi_blind_v1/Dec11_0400_5h/` |
| 调度日志 | `logs/tgi_blind_v1/Dec11_0400_5h_schedule/` |
| 延后验证结果 | `logs/tgi_gpu_validation/dec11/`。验证进程逐项写证据，结束时写资源比较。 |

## 修复内容

- **平地边界**。训练使用六个连通平地 tile 形成的 48 m × 8 m 平地带，从带中央出生。中心可向每侧纵向行进约 23.55 m，横向给足轮足边距。实际环境将离开保护边界记为截断，想象在同一位置条件停止 bootstrap。平地 0.75 m/s 跑满 10 秒只需要 7.5 m。此前每 tile 的 ±3.2 m 截断会过早结束高速评测。
- **接触聚合**。前三个子步复用控制器已经刷新且通过物理 receipt 排序的传感器视图。设备张量累计非轮最大力，第四个子步再合并。四轮力仍取第四个求解子步，按末端机身姿态转换到机身系。任何子步达到 60 N 都触发严重标签及终止；10–60 N 归入轻触。路径没有新增每子步的显式 GPU 到 CPU 读取。
- **平地速度课程**。纯前后、纯侧移和纯偏航使用独立的带符号技能。至少 50 个纯技能控制步后考察跟踪误差、横向或非命令轴漂移、有向实测幅值与存活。晋级幅值上界为目标的 1.35 倍。耦合命令使用各自分量的速度范围，保留独立的 20% 目标范围采样。站立保持原有的稳定性判据。
- **Replay 起点**。近期与历史样本共用起点有效性过滤，检查终止、有限值、命令模式、地形等级和帧索引。历史还检查完整窗口的 episode 步序、目标及地形标签，五帧在同一有效窗口内重建。历史无可用起点时回退近期物理数据。
- **Warp 兼容性**。原场景在 3.11 的原生盒体 CCD 下因 1 mm margin 拒绝编译，后续 1024 环境还出现高分辨率 hfield 的单对接触溢出。两个 V1 后端共同采用零 margin 的单接触 CCD，将物理高程场分辨率从 5 cm 改为 12.5 cm。显式垂直台阶盒、2–20 cm 难度和 281D 特征保持原定义。现场驱动只支持 CUDA 12.2，Warp 自动使用 eager 模式。驱动与依赖维持现有版本。
- **计时与诊断**。有效训练计时从 warmup 后开始，独立统计实际计时区间内的 transition 数。固定评测和 checkpoint 保存位于迭代计时区间外。按原 CLI 的有序停止机制保存完整 checkpoint。

## Rolling Gate 与真实力阈值

CPU 数值探针的命令顺序为直行、vy 0.05/0.10/0.20/0.30 m/s、wz +0.8/−0.8 rad/s。

| 地形 | raw relief | plane-residual relief | raw gate | plane-residual gate |
|---|---:|---:|---|---|
| 平地 | 0 m | 0 m | 1.000, 0.961, 0.852, 0.527, 0.237, 0.527, 0.527 | 同左 |
| 平坦 12% 坡 | 0.1008 m | 约 0 m | 全为 0 | 1.000, 0.961, 0.852, 0.527, 0.237, 0.527, 0.527 |
| 12 cm 立面边缘 | 0.1200 m | 0.1101 m | 全为 0 | 全为 0 |

vy=0.05 和 0.10 m/s 时，腿运动及抬升项仍保留约 96% 和 85% 的门控。当前缺少足以归因的短训结果，保留 raw 默认值和已有奖励权重。CPU MuJoCo 原生力传感器受控探针实测 0、11.82、16.82、21.82、34.32、59.32、71.82 N，覆盖低于轻触、轻触和严重碰撞三类。Warp 的同场景力值与 CPU 最大差低于 0.00004 N，三类标签一致。独立四子步 MuJoCo 物理探针实测 146.82、69.75、27.47、5.23 N，说明末步取值会遗漏严重冲击。Go2W 覆盖轨迹中有终止碰撞，未出现仅前三子步超过 60 N 的事件。该边界由物理力序列和聚合回归分别验证。 [CPU 原始证据](../../logs/tgi_gpu_validation/b-cpu-probes.json) · [双后端证据](../../logs/tgi_gpu_validation/dec11/b-physics-1.json) · [四子步物理探针](../../logs/tgi_gpu_validation/dec11/b-native-early-impact-cpu.json)

## 已完成的验证

- 46 项 CPU 测试通过。包含严格的历史数据、平地边界及晋级测试，以及前子步碰撞峰值与终点轮力的回归。Ruff、`git diff --check`、启动脚本 `bash -n` 均通过。
- 最终 12.5 cm 物理高程配置下，三个 128 环境配置均采集 7,552 条真实 transition，每组经过 28 次 WM、13 次 Actor、104 次 Critic 更新。每组保存完整 checkpoint 和 Actor 文件，均由 CPU MuJoCo 加载冻结 Actor 并完成 25 个固定案例。随机初始化后的短 smoke 综合分均为 0。指标已用于链路验证。

| Stage A | Replay 终止或截断数 | 严重碰撞标签 | 最后一轮 Actor 梯度范数 | 第 8 步归一化 WM 均方误差 | 峰值整卡占用 |
|---|---:|---:|---:|---:|---:|
| H8 | 596 | 73 | 3.123 | 22.333 | 1,237 MiB |
| H16 | 594 | 70 | 8.462 | 19.769 | 1,237 MiB |
| H32 | 624 | 81 | 10.562 | 22.262 | 1,212 MiB |

三组轮接触比例约 12.5%–12.7%，均有有效原生接触标签。严重碰撞和力损失均经过更新。 [H8 原始证据](../../logs/tgi_gpu_validation/a-h8-r2/validation.json) · [H16 原始证据](../../logs/tgi_gpu_validation/a-h16-r2/validation.json) · [H32 原始证据](../../logs/tgi_gpu_validation/a-h32-r2/validation.json)

## 双后端验证与选型

最终场景通过 Stage B。站立、前进、左向腿部扰动及 Level 0 台阶接近的同起点单步对拍，关节位置 RMSE 最大 0.00122 rad，轮速 RMSE 最大 0.303 rad/s。PD 公式误差为 0，两个后端各记录 5 个严重碰撞并正确终止。轮力坐标变换、平地边界、台阶高度、pre-reset 末端及实际 Replay 动作通过检查。

从同一初态开放运行 24 步时，后端差异随接触累积。前进案例的轮速 RMSE 为 16.42 rad/s，左向扰动为 4.48 rad/s，对应轮力分量 RMSE 为 44.98 N 和 40.86 N。这两个案例每步非轮碰撞等级一致。触地后的控制效果需要在各自后端评测，单步对拍只验证局部物理链路。 [Stage B 全部场景](../../logs/tgi_gpu_validation/dec11/b-physics-1.json)

最终 12.5 cm 场景的 H8 资源对照使用相同的 WM batch 512 和 Actor batch 256。每档完成 60 次迭代，吞吐计算排除 warmup。整卡峰值来自约每秒一次的 `nvidia-smi` 采样，含 Warp 和桌面进程。

| 环境数 | transitions/s | 秒/迭代 | 整卡峰值 MiB | PyTorch allocated / reserved MiB | 平均利用率 | CPU RSS MiB | checkpoint 大小 / 保存 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1024 | 2,625 | 0.975 | 4,214 | 326 / 466 | 71.4% | 2,096 | 181 MiB / 136 ms |
| 2048 | 3,405 | 1.504 | 7,298 | 489 / 604 | 78.8% | 2,115 | 341 MiB / 248 ms |
| 4096 | — | — | 推算 13,466 | — | — | — | 超过 12,282 MiB 总容量，未启动 |

| 环境数 | 仿真每控制步 | WM 每次更新 | Actor BPTT 每次更新 | Critic 每次更新 | Replay 每批 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 262.8 ms | 41.8 ms | 52.3 ms | 8.8 ms | 1.6 ms |
| 2048 | 474.6 ms | 41.9 ms | 52.0 ms | 8.7 ms | 1.6 ms |

2048 环境比 1024 多约 30% 的真实采样吞吐，实测峰值留出 4,984 MiB。正式训练采用 2048 环境、H8、WM window 8、281D、WM batch 512、Actor batch 256、OU 0.15、零初始化和固定八地形比例。 [资源对照原始证据](../../logs/tgi_gpu_validation/dec11/benchmarks.json)

## Stage D 短训与剩余风险

- 有效训练 **180.06 秒**，121 次迭代，采集 749,568 条物理 transition（含 warmup），726 次 WM、81 次 Actor、648 次 Critic 更新。有效区间吞吐约 3,435 transitions/s，整卡峰值 7,302 MiB，留出 4,980 MiB。PyTorch 峰值已分配/保留为 489/608 MiB。训练日志未出现 OOM、NaN 或捕获到的碰撞缓冲溢出。
- Replay 有八种地形，最终 524,288 条保留记录的轮接触标签比例为 12.0%。共有 6,453 条严重碰撞标签，前五个控制步内为 0。终止与截断的 episode 步数中位数为 8，短训策略和探索仍频繁跌倒。左右纯侧移分别有 9,849 和 9,901 条记录，其中 903 和 1,068 条命令幅值超过 0.20 m/s，双方向都覆盖至约 0.35 m/s。
- 第 10 到第 120 次迭代的 WM 日志中，H8 基座线速度 RMSE 从 0.540 降到 0.367 m/s，角速度 RMSE 从 4.507 降到 3.535 rad/s。轮接触召回从 0.170 升到 0.590，轮力 RMSE 从 81.2 增至 84.3 N。严重碰撞头在默认分类阈值下召回为 0，稀有事件质量仍需跟踪。该日志基于采样训练窗口。H16/H32 留出动作响应对拍留待模型进一步收敛后执行。
- 最后日志段 Actor 梯度范数约 15.1，Actor/Critic loss 分别为 8.53 和 0.284。CPU MuJoCo 的 25 个 compact 固定案例完成，综合分为 0。短训验证了采集与优化链路，稳定速度跟踪及 20 cm 越障能力仍待长训和评测。 [短训证据](../../logs/tgi_gpu_validation/dec11/d_short-run-1/validation.json) · [指标](../../logs/tgi_gpu_validation/dec11/d_short-run-1/tgi_metrics.jsonl) · [固定评测](../../logs/tgi_gpu_validation/dec11/d_short-run-1/fixed_000121.json)

另一项 Warp 训练（PID `162106`）结束后，验证进程才开始复测 A、B、C、D。资源等待期间每 30 秒执行一次只读检查。2026-12-10 22:43 北京时间通过启动门控并写入 `validated.json`，该文件绑定源码、配置和每阶段证据摘要。验证中检测到冲突时只停止自身试跑。延后验证到 03:57 尚未完成时停止提交运行，04:00 的任务会因为缺少验证凭据而跳过。

正式脚本再次检查 GPU compute PID、至少 7,887 MiB 空闲显存、4,096 MiB 可用内存、12 GiB 可用磁盘、同名任务和启动时间窗口。通过后每 10 秒记录整卡显存、利用率和温度。训练每 1,800 秒有效时间执行 compact Actor-only 评测，保留 `best.pt`、`latest_actor.pt` 和完整 `last.pt`。异常退出保留 traceback 与退出状态。

## 查看和取消

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-tgi-blind-v1
job_dir=logs/tgi_blind_v1/Dec11_0400_5h_schedule

atq
at -c 17 | tail -3
cat "$job_dir/validation_status.json"
tail -f "$job_dir/validation_worker.log"
cat logs/tgi_gpu_validation/dec11/benchmarks.json
cat "$job_dir/validated.json"
cat "$job_dir/status.tsv"
```

任务到点后可查看 `launch.log`、`gpu_10s.csv`、`training.stdout.log` 与 `training.stderr.log`。训练指标在输出目录的 `train_log.csv` 和 `tgi_metrics.jsonl`。

```bash
atrm 17
# 可选，同时取消等待中的 GPU 验证。
kill -TERM "$(cat "$job_dir/validation_pid")"
```

这次没有提前启动五小时训练。原 worktree、原训练进程、系统 CUDA、驱动与 Python 环境均未修改。
