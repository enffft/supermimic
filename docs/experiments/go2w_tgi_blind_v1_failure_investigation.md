# Go2W TGI Blind V1 长训失败调查

**首要故障是执行器控制列错位。** Go2W 控制器按左前、右前、左后、右后的逻辑顺序计算力矩，UniLab 的全列写入却直接把该向量复制到物理后端。运行时电机列是右前、左前、右后、左后。四条腿和四个轮子的左右反馈因此互换。原地零动作也会因错误反馈而倾倒。只在 CPU 探针中按电机名修正列序，零动作从 0.68 秒跌倒恢复到至少 5 秒稳定站立。正式 Warp 训练保存的 163 条空中 transition 也复现了同一错接。

最终 checkpoint 中还观察到第二条失效机制。当 Critic 预测继续存活的收益为负，现有 Actor 目标会在部分状态上给出提高预测终止概率的梯度。它可能加剧已经出现的摔倒行为。仅凭这次终点抽样无法估计它对整个长训的影响。

## 运行与评测结果

- 训练分支为 `experiment/go2w-tgi-blind-v1`，启动提交为 `a0c0d9b26ce9b79a3dac81210ba8e2373ef42d85`。现场 UniLab HEAD 为 `794c0bbd67771ac48407e084c0164c0e841bfd97`。正式运行使用 2048 个 Warp 环境、H8、WM window 8 和从零初始化的 253D 盲踏 Actor。2026-12-11 04:00:01 北京时间启动，08:26:32 按用户要求正常退出并写盘。有效训练 15,941.213 秒，10,557 轮，54,181,888 条采集 transition。Actor 更新 10,517 次，WM 更新 63,342 次，Critic 更新 84,136 次。
- 8 次定时 compact 评测与停止后的最后一次 compact 评测均为 0/25。前两次均为姿态跌倒，自第 3,576 轮起各次均为严重碰撞。保存逻辑在分数严格提升时才替换 `best.pt`，所以同为零分时保留了第 1,196 轮。最终 `latest_actor.pt` 与 `last.pt` 中的 Actor 权重一致。 [训练与选优代码](../../tools/train_go2w_tgi_blind_v1.py#L73)
- 停训后使用原评测链路在 CPU MuJoCo 独立复核两个权重，各用 3 个种子、183 个案例，均为 0/183。范围包括停止、三轴单独和耦合命令、切换、粗糙地、坡道及 2–20 cm 台阶和楼梯。 [固定评测代码](../../tools/evaluate_go2w_tgi_blind_v1.py) · [归档证据](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

| 权重 | 轮次 | 通过 | 姿态跌倒 | 严重碰撞 | 中位存活 |
|---|---:|---:|---:|---:|---:|
| `best.pt` | 1,196 | 0 / 183 | 183 | 0 | 10 步 / 0.20 s |
| `latest_actor.pt` | 10,557 | 0 / 183 | 0 | 183 | 11 步 / 0.22 s |

## 1. 左右执行器错接的因果验证

### 错误如何产生

1. `Go2WMixedAction` 按关节名读取 `qpos/qvel`，对腿计算位置 PD，对轮计算速度反馈，将逻辑顺序的力矩交给 `set_joint_effort_target`。左前和右前髋关节的姿态及反馈符号可以不同。 [逻辑顺序和 PD](../../src/unisupermimic/tasks/velocity/go2w/contract.py#L10) · [控制提交](../../src/unisupermimic/tasks/velocity/go2w/manager_terms.py#L92)
2. UniLab 的 `Entity._set_joint_control_target` 已将关节映射到实体的电机列。接着 `EntityData._write_tensor_ctrl` 在 `selected_ids_array == entity_ids_array` 时走 `control.copy_(values)`。这个判断只确认全选且与实体顺序一致，直接复制还需要实体的电机列恰好按后端自然顺序排列。本例该条件不成立。后端自然顺序的正确置换是 `[3,4,5,0,1,2,9,10,11,6,7,8,13,12,15,14]`。
3. 在 CPU Manager 上写入 16 个不同的标记值。实际控制缓冲为 `[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]`，按真实 actuator transmission 应为 `[4,5,6,1,2,3,10,11,12,7,8,9,14,13,16,15]`。安装的 Warp 后端 `step_tensor` 将收到的控制矩阵原顺序复制到设备 `ctrl` 平面。 [探针](../../tools/investigate_go2w_tgi_failure.py) · [标记及新旧列序](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

### 只修改控制列的反事实

| 零速命令测试 | 物理路径 | 结果 |
|---|---|---|
| 零动作 | 原 UniLab CPU Manager | 34 步后跌倒，终点机身竖直投影 0.220 |
| 零动作 | 同一 CPU Manager，仅按实际电机列写力矩 | 250 步上限无终止，终点高度 0.364 m，竖直投影 0.999996，无非轮接触 |
| 零动作 | 原生 MuJoCo，同一生成场景和默认姿态，按电机名写力矩 | 250 步上限无终止，终点高度约 0.364 m |
| 冻结的第 1,196 轮 Actor | CPU Manager，仅修正电机列 | 单次无 yaw 扰动的停止测试站满 250 步 |
| 冻结的第 10,557 轮 Actor | CPU Manager，仅修正电机列 | 单次无 yaw 扰动的停止测试 13 步后姿态跌倒 |

用原固定评测的 compact 案例、种子 2026、冻结权重和按名接线再次评测。第 1,196 轮通过 1/25，仅通过停止，站立 200 步的 vx、vy、yaw RMSE 为 0.031、0.036 m/s、0.063 rad/s。0.30 m/s 前进命令下实际均速约 −0.002 m/s，仍未跟上运动命令。第 10,557 轮通过 0/25，全部因姿态跌倒，中位存活 27 步。两组结果区分了 CPU 评测路径中的映射错误与最后策略本身的失稳。 [修正映射后的 50 条案例](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

在原路径，前轮首次着地后第 17 个物理子步出现显著错位。首个误差约 0.227 N·m，翻倒前分量差曾达到 90.86 N·m。这里是同名目标与实际提交值的差，单个电机的力矩仍受自身力矩上限约束。修正组保留同一 MJCF、初始姿态、关节增益、模拟步长、碰撞阈值与终止逻辑。以上结果验证了控制列错位对 CPU 站立失败的直接因果作用。 [逐项记录](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

### 正式 Warp Replay 的独立取证

按固定种子从末尾 Warp Replay 选取平地复位后的第 0、1、2 个控制步，并以原生 CPU MuJoCo 从记录的 `s` 重放 4 个 5 ms 子步。使用 Replay 中实际探索、裁剪后的 `a`，两组仅改变将 PD 力矩交给哪个电机。去掉任一重放组发生接触的案例。Replay 不保存轮角，此处从无接触窗口比较腿轮速度，避免用未知轮角解释接触误差。共保留 163 个 transition。

| 复位后控制步 | 样本 | 错接复现腿 / 轮 RMSE | 按名接线腿 / 轮 RMSE |
|---|---:|---:|---:|
| 0 | 64 | 0.00000642 / 0.00000364 | 2.02 / 2.56 |
| 1 | 64 | 0.00000357 / 0.00000619 | 1.81 / 4.66 |
| 2 | 35 | 0.0000196 / 0.0000301 | 2.38 / 8.57 |

单位为 rad/s，参考值是真实 Warp `s1`。错接的原生重放在三组上均复现 Warp 的关节响应，误差约为 10⁻⁵ rad/s。该证据将同一错误定位到正式训练数据，覆盖复位初期的动力学。修正映射后的 Warp 站立和长时控制尚待在 Warp GPU 仿真中验证。 [Replay 证据和复现代码](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json) · [CPU 重放](../../tools/investigate_go2w_tgi_failure.py)

### 原验证为何没有发现

Stage B 比较 `mixed_torque(...)` 与 ActionTerm 的 `tensor_target`，两者位于同一个逻辑空间，因而可同时正确。它没有检查实际提交的 `ctrl` 与模型中 `actuator_trnid` 的对应关系。CPU 和 Warp 共用同一个上层写入路径，两者单步接近也无法排除共有错误。Stage A 通过了采集、更新和序列化，但短训已有 8 步 episode 中位数、固定评测 0/25。启动门控将这些作为链路验证结果，通过条件里缺少稳定站立与单关节定向响应。 [Stage B 测量位置](../../tools/validate_go2w_tgi_physics.py#L76) · [原先的 GPU 验证记录](go2w_tgi_blind_v1_gpu_validation_report.md)

## 2. 训练为何持续收集失败数据

| 证据 | 观察 |
|---|---|
| 正式 Warp Replay 末端 524,288 条 | 45,434 条 episode 端点，中位 11 步，只有 2 个端点达到至少 1 秒。43,287 条严重碰撞记录全部终止，占端点 95.3% |
| 第 10,550 轮课程统计 | 4,922,080 次有效尝试，0 成功、0 晋级，只有 500 次超时。倒地和碰撞标记可重叠 |
| 平地侧移采样 | 两方向各 9,669 / 9,695 条纯侧移记录，最大约 0.350 / 0.349 m/s。真实平地 episode 寿命远短于纯技能晋级要求的至少 50 控制步 |
| 历史数据 | 历史成功窗口和 Actor 历史成功起点占比都是 0。稀有接触池有 2,048 个窗口。历史分支未为这次运行提供任何成功起点 |
| 期末 WM | H1 / H8 基座线速度 RMSE 为 0.054 / 0.240 m/s，角速度 0.548 / 2.220 rad/s。轮力 RMSE 61.34 N，严重碰撞头精确率 0.849、召回率 0.855 |
| 期末真实速度 | vx、vy、yaw RMSE 分别 0.353 m/s、0.243 m/s、1.265 rad/s |

WM 的 H8 线速度 RMSE 从第 50 轮的 0.405 降至 0.240 m/s，角速度从 3.873 降至 2.220 rad/s。数据来自采样训练窗。WM 改善说明它学到了这套错接系统的一部分动力学，不能推断它学会了正确电机连接下的动作响应。Replay 保存的是实际送入 ActionTerm 的归一化动作，电机错位在后续力矩写入发生，换一份归一化动作标签无法还原正确的联合动力学。第 1 步误差较小也掩盖不了接触和多步状态误差。 [Replay、课程与 WM 训练统计](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

CPU 原路径的最后权重在零速度命令下，第 8 步腿动作绝对均值为 0.611、轮为 0.977。第 11 步躯干碰撞在第 3 个物理子步达到约 2,058 N，末子步仍约 1,995 N。轮地触碰正常归入轮通道。这次严重事件远离 60 N 阈值，调高阈值无法修复本次摔倒。原地零动作也会因为执行器错位倾倒。平地越界截断、历史成功起点重建及更高等级任务均没有解释这两项观察。 [启动轨迹与峰力摘录](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

## 3. Actor 目标与 Rolling Gate

Actor 以累计存活概率给每步奖励及末端 Critic 值加权。令 $d_t$ 为第 $t$ 步软终止概率，$G_{t+1}$ 为第 $t$ 步后继续存活时的条件回报。该步终止概率的目标导数为负的 $G_{t+1}$，乘以此前的存活概率和对应折扣。未来回报为负时，增大终止概率可提高目标。V1 取几何终止和严重碰撞概率的最大值，只有有效分支会收到 continuation 梯度。严重碰撞没有独立的即时代价，轻碰有单独项。 [Actor 目标和 bootstrap](../../src/unisupermimic/rl/algos/supermimic/learner.py#L1037) · [真实奖励与终止](../../src/unisupermimic/tasks/velocity/go2w/manager_terms.py#L430)

用最终 checkpoint 的 WM、Actor、Critic 和 256 个按正式采样逻辑抽取的真实近期起点，在 CPU 跑 H8，不更新网络。各步样本中，提高软终止概率可提高目标的比例为 79.7%–88.3%。直接提高严重碰撞头概率在最初 3 步的样本平均有 30.7% 给出正目标导数。83.6% 的终点 Critic bootstrap 为负，均值为 −1.517。只切断 continuation 的反传后，Actor 梯度与原梯度余弦为 0.939，梯度向量差的范数为 2.202，原梯度范数为 5.917。这说明该激励进入了实际 Actor 梯度。它不能量化各次更新走向，更不能证明修正电机列后仍会出现同等幅度的行为。 [离线 H8 梯度记录](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

第 10,550 轮加权每步奖励中，腿速项 −0.1272、横滚俯仰角速度项 −0.0440、非必要抬轮项 −0.0188，XY 和 yaw 跟踪分别 +0.0381、+0.0184。该数值已乘 0.02 s，终止项为 0。早期终止可能让 Actor 少承担后续负项。末期日志的平均 Rolling Gate 约 0.950，和机器人大多停留在地形的出生平台附近相符。平地 vy 0.05 / 0.10 m/s 时，门控确实仍有 0.961 / 0.852。12% 平坦斜坡上 raw relief 给出门控 0，去平面残差模式则复现平地门控。在 12 cm 台阶边缘两种模式都给出 0。这些是值得在正确执行器上复测的尺度与门控问题，本轮没有足够的受控训练结果判定它们各自造成了多少失败。 [奖励及门控对照](go2w_tgi_blind_v1_gpu_validation_report.md#rolling-gate-与真实力阈值) · [训练奖励摘录](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)

## 4. 修复和复测顺序

1. **修正执行器写入并绑定版本。** 在 Go2W 动作路径使用预解析并缓存的后端电机列，或升级到经过验证的 UniLab scatter 修复。自动测试应覆盖 16 列非对称标记、电机实测力矩、单轮单腿定向脉冲、归一化动作与实际 `ctrl` 的映射、旧 checkpoint 显式拒载或独立标识。CPU 与 Warp 分别与模型 transmission 对照。
2. **增加正式训练准入。** 两个后端分别验证平地零动作稳定站立、分别施加正反单轮脉冲，之后再验证 128 环境链路、显存和固定评测。以真实姿态存活时长、碰撞、跟踪和非零成功信号决定是否有资格长训。原来仅有 A–D 的执行通过及有限 loss，无法满足该要求。
3. **用正确动力学重新采集。** 正式重训从零初始化，避免复用本次 WM、Critic、Replay、课程状态或 Actor 作为默认起点。本次 checkpoint 保留用于回归和错接对照。先验证平地和 Level 0 台阶的真实轨迹与 H8 动作响应，再对比是否需要调整 continuation 梯度或奖励尺度。冻结策略修正后的个别站立成功不能代替新训练。
4. **仅在映射验证后评估奖励修复。** 以相同初始状态、数据和命令对比现有 continuation 与阻断终止梯度、合理终端成本或生存基线之一。保存同样的梯度指标、同一终止标签质量及实测步态，区分目标设计改变与接线修复带来的收益。

本次只提交调查、证据摘录与 CPU 复现脚本。映射更正限定在探针进程内。没有修改训练运行代码、UniLab、驱动或 Python 环境，也没有启动训练、GPU 验证或新定时任务。未验证修正映射后的 Warp 仿真链路、长期任务成功率和 20 cm 越障。

## 复现

在具备原始 `last.pt`、两个 Actor checkpoint 及同一 UniLab / MuJoCo 环境的独立 worktree 中运行。探针内存映射 Replay，抽取小批样本，结果写到新输出路径。固定评测默认使用 CPU、关闭探索。

```bash
run=logs/tgi_blind_v1/Dec11_0400_5h
python_cpu=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

"$python_cpu" -m tools.investigate_go2w_tgi_failure \
  --run "$run" \
  --output "$run/post_stop_evaluation/failure_probes_reproduced.json" \
  --mapped-evaluation

"$python_cpu" -m tools.evaluate_go2w_tgi_blind_v1 \
  --checkpoint "$run/latest_actor.pt" \
  --output "$run/post_stop_evaluation/latest_actor_reproduced.json"
```

把最后一条命令的 checkpoint 换成 `best.pt` 并使用独立输出路径可复现最早零分模型。机器可读证据已经归档，原始训练日志和模型权重留在主机该次运行目录。 [归档证据](../validation/go2w_tgi_blind_v1_failure/dec11_evidence.json)
