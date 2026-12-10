# Go2W TGI Blind V1 GPU 验证与定时训练

截至 2026-12-10 晚间，修复已完成，128 环境 GPU 完整链路通过。另一项 4096 环境 Warp 训练随后占用 GPU。剩余 GPU 验证交由独立本机验证进程，等显卡空闲再运行。五小时正式训练由已注册的 `at` 任务启动，前提是验证凭据齐全且到点时 GPU 与主机资源满足条件。

| 项目 | 值 |
|---|---|
| 工作区 | `/home/yifeiy/ws_go2_unilab/supermimic-go2w-tgi-blind-v1` |
| 分支 | `experiment/go2w-tgi-blind-v1` |
| 审计起点 | `23f864e7294a4d8f729c6c08841c063e0809d63a` |
| 最终实现提交 | `af79d667ffc3ff863176affacc8d08304bdb94c6`。启动凭据校验当前包含本报告的 checkout 提交、源码状态与配置摘要。 |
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

vy=0.05 和 0.10 m/s 时，腿运动及抬升项仍保留约 96% 和 85% 的门控。当前缺少足以归因的短训结果，保留 raw 默认值和已有奖励权重。CPU MuJoCo 原生力传感器受控探针实测 0、11.82、16.82、21.82、34.32、59.32、71.82 N，覆盖低于轻触、轻触和严重碰撞三类。Warp 上的同场景量值及 Go2W 四子步物理对拍由延后验证完成。 [CPU 原始证据](../../logs/tgi_gpu_validation/b-cpu-probes.json)

## 已完成的验证

- 46 项 CPU 测试通过。包含严格的历史数据、平地边界及晋级测试，以及前子步碰撞峰值与终点轮力的回归。Ruff、`git diff --check`、启动脚本 `bash -n` 均通过。
- 最终 12.5 cm 物理高程配置下，三个 128 环境配置均采集 7,552 条真实 transition，每组经过 28 次 WM、13 次 Actor、104 次 Critic 更新。每组保存完整 checkpoint 和 Actor 文件，均由 CPU MuJoCo 加载冻结 Actor 并完成 25 个固定案例。随机初始化后的短 smoke 综合分均为 0。指标已用于链路验证。

| Stage A | Replay 终止或截断数 | 严重碰撞标签 | 最后一轮 Actor 梯度范数 | 第 8 步归一化 WM 均方误差 | 峰值整卡占用 |
|---|---:|---:|---:|---:|---:|
| H8 | 596 | 73 | 3.123 | 22.333 | 1,237 MiB |
| H16 | 594 | 70 | 8.462 | 19.769 | 1,237 MiB |
| H32 | 624 | 81 | 10.562 | 22.262 | 1,212 MiB |

三组轮接触比例约 12.5%–12.7%，均有有效原生接触标签。严重碰撞和力损失均经过更新。 [H8 原始证据](../../logs/tgi_gpu_validation/a-h8-r2/validation.json) · [H16 原始证据](../../logs/tgi_gpu_validation/a-h16-r2/validation.json) · [H32 原始证据](../../logs/tgi_gpu_validation/a-h32-r2/validation.json)

## 尚待 GPU 空闲的验证与选型

| 项目 | 当前状态 |
|---|---|
| B 双后端 | 初版 5 cm 方案的 24 步左移对拍超过初始轮速误差检查值，约 3.69 rad/s。最终方案需要验证同起点同动作下的单步一致性，并单列多步累计差异。阶段会检查 PD、轮力坐标、峰值标签、几何、reset 和 Replay 动作。 |
| C 1024 | 5 cm 试跑因 Warp 高程场接触溢出停止，吞吐数据不用于正式选型。12.5 cm 版本待完整复测。 |
| C 2048 | 5 cm 试跑遇到另一 GPU 进程，验证程序仅终止了自己的试跑。12.5 cm 版本待完整复测。 |
| C 4096 | 当前无有效实测。最终先测 1024 和 2048，再根据实际整卡显存变化判断 4096 是否留有至少 1 GiB 余量。容量预测不足时记录跳过原因。 |
| D 短训 | 待使用通过 C 的配置运行 180 秒有效训练，检查有限性、优化、接触标签分布、严重碰撞是否集中在启动后、Replay 和 Actor-only 固定评测。 |
| 正式配置 | H8、WM window 8、281D、WM batch 512、Actor batch 256、OU 0.15、零初始化、固定八地形比例。并行数暂未批准，以实测吞吐量和整卡显存余量选定。 |

观察到另一项 4096 环境、240 分钟的 Warp 训练，PID `162106`。没有操作该进程。延后验证进程每 30 秒做一次只读资源检查，等 GPU 没有其他 compute PID 后依次运行 A、B、C、D。它只在完成关键验证后写出 `validated.json`，该文件绑定源码、配置和每阶段证据摘要。验证中检测到冲突时只停止自身试跑。延后验证到 03:57 尚未完成时停止提交运行，04:00 的任务会因为缺少验证凭据而跳过。

正式脚本再次检查 GPU compute PID、至少 1 GiB 的验证显存余量、可用内存、磁盘、同名任务和启动时间窗口。通过后每 10 秒记录整卡显存、利用率和温度。训练每 1,800 秒有效时间执行 compact Actor-only 评测，保留 `best.pt`、`latest_actor.pt` 和完整 `last.pt`。异常退出保留 traceback 与退出状态。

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
