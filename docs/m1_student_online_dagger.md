# M1 Teacher–Student 在线 DAgger 开发

2026-12-21 · Pure PD · Assisted Grasping · Oracle 6D Command

本次完成代码与正确性验证。依据用户最新指令，30–60 分钟 Student 训练及完整 800 条训练布局 RSI 池采集留待后续启动。测试中只执行固定权重物理回放、梯度检查和临时目录中的两次单更新（含恢复），尚无可评价的正式 Student 策略。

## 1. Teacher 和部署合同

实验源为 `logs/m1_multiball/tracking_only_reward.yhbSXyol/C/final/teacher.pt`，周期 27627，Teacher SHA256 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`。读取 checkpoint 的 INPUT_CONTRACT、NETWORK_CONTRACT、物理控制 identity 和各归一化 buffer，严格验证后将 Teacher 全部参数冻结。原 Controller 仅提供机器人及执行资产 metadata。Student 通过独立 CLI 运行，无 WM、Critic、前馈 Dynamics、PPO 更新。

| 接口 | Teacher | Student |
|---|---|---|
| Encoder 输入 | 10×56 未来参考特征 | 10×78 历史本体观测 + 4D Task + 6D Command |
| Encoder 网络 | 560→512→256→128→64 | 790→512→256→128→64 |
| Latent | tanh，64D | tanh，64D |
| Decoder | 854→512→256→128→23 | C 组冻结参数副本 |
| 夹爪 | 当前参考执行开度 | 独立 854→128→1，sigmoid 映射至实际开度范围 |
| 执行 | Motion23 → Motor23 | Motion23 → Motor23 |

Student 新 Encoder 和轻量夹爪头从随机参数初始化。Teacher 的历史观测标定、Task/Command scale、±15 截断、动作中心、分方向 tanh 幅度按原 checkpoint 保留。历史帧含真实上一 Motor23。Task 由实际活动球/合法投放目标的机体系相对三维坐标及 PLACE mode 构成。Command 为现有参考控制时钟产生的 vx、vy、wz、tcp_body_x、tcp_body_y、tcp_body_z。任务目标及 oracle command 由环境提供。Student.forward 只接收 history、task、command，参考特征、frame、clip、专家标签留在环境及 Replay 侧。

辅助夹取全程开启。同一个 `bank.reference_gripper=True` 保留 C 组 45mm 捕获区、实际闭合夹爪判断、真实 CONNECT 锚点、实际抬升、抓取等待、合法释放、掉球终止、球目标切换。Student 推理的最后一维来自独立预测头。Teacher 的参考开度覆盖仅用于查询专家标签、生成专家 RSI 和 oracle gripper 对照。运动执行采用实际默认站立角和增量边界，腿部 Kp/Kd 250/9、臂部 32/1、轮速及夹爪标定仍为原模型。

## 2. Physical RSI 与困难采样

`pool` 入口按训练集目录固定顺序建立 Motion Bank，冻结 C Teacher 从真实出生状态闭环运行，每个 50 帧时间片及 phase 发生变化时检查状态。复用 DifficultStarts 的每 bin 容量 3 和按 phase 的替换机制。只采集有限、无 native 数值异常、未终止、机身高度大于 0.24m、XY 偏差小于 0.18m、TCP 偏差小于 0.12m、姿态误差小于 0.30rad 且持球条件有效的物理状态。

快照包含完整机器人和物体 qpos/qvel、last、实际 24D ctrl、参考 clip/frame、观测历史、任务 gate、elapsed、已放置球、稳定持球计时及 CONNECT active/data。使用现有恢复方法，重新计算 native 物理观测。池通过 Teacher SHA、执行合同及有序参考文件 SHA256 隔离；旧 Dynamics Teacher 的状态池不用于本实验。生成时有独立 manifest 和各 phase 数量，训练时将已经生成的 Teacher seed shards 保存在 CPU 侧，以有限容量接受稳定的在线 Student 中间状态。完整训练池尚待生成。

采用 30% 完整出生、30% 均匀 RSI、40% 困难 RSI。原 DifficultStarts 访问计数、先验平滑失败概率 (failures+0.12)/(visits+4) 和同 clip 内前序权重传播 1/0.8/0.64 沿用。新 Student 路径每个采集更新块对近期 visits/failures 乘 .995，原始累计计数继续保存。每 25 块刷新分布。在尚未观察到失败时困难采样均匀退化。记录每片段访问、失败、初始化数、tracking error 及采样概率。真实失败对应导致失败的控制帧片段；数值异常行不计作正常任务失败。

## 3. 在线采集和优化

每个控制步由当前真实物理状态构建共同的 history/task/command，同时提供 560D reference 给冻结 Teacher 专家查询。Teacher 标签为 latent 及真实 SI Motion23（包含最终参考开度）。默认 Teacher 执行概率 0，Student 执行实际 Motor23。可选 `--teacher-probability` 以离散行级选择执行专家动作，按真实采集数线性衰减，默认衰减长度 2,000,000。日志记录实际专家执行数量。每个采集步使用原 MuJoCo 物理协议推进，不做动作插值。

在线 CPU ring 保存共同观测、Teacher latent、Teacher SI motion、实际 Motor23、动作来源和训练片段索引。默认容量 131072，按 float32 估计约 460 MiB（以日志实际 bytes 为准）。每个监督 batch 中 50% 从最新采集块抽样、50% 从整个保留 ring 抽样。生成 RSI 池仅保存物理状态。训练入口的监督数据从实际在线交互开始积累。

[ L = (L_{leg}+L_{wheel}+L_{arm})/3 + 0.1 L_{latent}+L_{jaw} ]

各动作组为实际 SI 目标误差除以对应关节策略工作空间全宽后的 MSE，夹爪全宽 0.05 m。latent 为逐通道 MSE。梯度通过冻结 Decoder 到 Student Encoder；优化器只持有新 Encoder 与夹爪参数。默认 AdamW 3e-4，梯度范数裁剪 1。

## 4. 终止与任务同步

沿用 C 的 grasp wait、lift gate、basket heading wait、物理释放、掉球及完整成功。Student 在正常真实轨迹推进的过程中自主执行；reference time 由现有事件约束推进。严重偏离连续 20 步（0.4s）判定，默认 XY > .35m、SO(3) > .75rad、操作/运输阶段 TCP > .30m；同时沿用 Recoverability 工作区、运动方向及任务目标可达性检查。阈值是本次依据原 Recoverability 及 C 的误差量级选取的初始宽容阈值，后续按实际 Student 冷启动统计验证。跌倒、物理任务终止、超时及 invalid native state 各按原有健康/终止状态处理。

有效有限的终止/纠错转移保留标签。MuJoCo QACC/QVEL 警告、自动 reset、无效状态、无效标签或实际 ctrl 映射不一致的行排除，单独恢复该行并保留首个异常证据。Student 的动作历史来自实际执行命令。

## 5. 正确性与性能

实际使用 C 始终冻结的 GPU Teacher，四个固定开发场景完整复播：

| 场景 | 控制步 | 成功 | 腿 RMSE rad | TCP RMSE m |
|---|---:|---|---:|---:|
| 541 | 1491 | 是 | .02609 | .01851 |
| 588 | 4022 | 是 | .03108 | .01817 |
| 352 | 6005 | 是 | .03216 | .01666 |
| 789 | 8344 | 是 | .03422 | .01759 |

平均腿 .03089rad、臂 .01083rad、高度 .003572m、TCP .01773m，与原报告同一评价结果。Student 测试读取相同冻结 Decoder，真实 Teacher latent 输入时自主运动 22 通道逐位相同。清除参考特征、改变 reference frame 而固定允许输入后 Student 输出逐位相同。单独 action loss 对 Encoder 参数梯度范数 .006619；Teacher 和 Decoder 参数均无梯度。夹爪标签实测 .050m，随机 Student 夹爪 .024927m。真实三步在线交互获得三条有效纠错样本，Teacher 执行计数零，历史上一 Motor23 与实际命令一致。

训练布局的真实 Teacher 第 354 步产生已抬升 CONNECT 快照。恢复 qpos/qvel、实际 ctrl、历史和 CONNECT 锚点后重复同一控制步，最大状态差 4.232e−6。小规模状态池测试检查生成 cardinality 与训练环境数组独立。环绕 Replay、前序片段困难权重及历史衰减、持续严重偏离和重置、Student 自主开度与 oracle 开度真实执行验证均通过。临时目录中的入口测试执行一次 online update 和恢复后一次 update，计数从 2 到 4 个真实转移，验证 Adam、Replay、快照、模型及恢复合同。48 项定向与历史回归测试通过。

RTX 4070 SUPER，10 个 CPU 物理线程，4 个训练布局、随机 Student 推理与冻结 Teacher 同步查询，4 步预热后每规模测 20 步。下表仅为无优化器、无完整 Replay/自适应统计开销的短推理物理对照。

| 环境 | 物理步/s | 双网络查询+物理步/s |
|---:|---:|---:|
| 128 | 13738 | 10442 |
| 512 | 29887 | 23469 |
| 1024 | 31734 | 25279 |

第一轮采用 1024 环境、每 8 个控制步采集 8192 个候选标签、4×2048 更新、同步批量 GPU 查询与更新。历史物理后端和线程池复用，所有 Replay/RSI 驻留 CPU。日志记录真实物理与端到端速度、有效标签速度、GPU 更新速度、CPU 核使用量、GPU 利用率、显存、RSS、恢复耗时及数据容量。正式采集/更新吞吐需在用户启动第一轮后实测。

[Teacher 复现与推理测量](results/m1_student_online_dagger/teacher_and_inference_probe.json) · [回归测试](results/m1_student_online_dagger/tests.log)

## 6. 运行命令

以下命令在后续启动训练时使用。统一入口为 `scripts/m1_student_dagger.py`。完整池采集、在线训练、评估和播放分别为 pool/train/evaluate/play。先生成训练布局池，再启动在线采集。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/student_bc.VE5O70DU/demos"
teacher="$logs/tracking_only_reward.yhbSXyol/C/final"
run="$logs/student_dagger_$(date +%Y%m%d_%H%M%S)"
pool="${run}_pool"

python scripts/m1_student_dagger.py pool \
  --controller "$controller" --clean "$clean" --teacher "$teacher" \
  --output "$pool" --envs 128 --device cuda

python scripts/m1_student_dagger.py train \
  --controller "$controller" --clean "$clean" --teacher "$teacher" \
  --pool "$pool" --output "$run" --max-minutes 40 \
  --envs 1024 --collect-steps 8 --updates 4 --batch 2048 \
  --teacher-probability 0 --eval-every-minutes 5 --device cuda

# 独立完整出生评估
python scripts/m1_student_dagger.py evaluate \
  --controller "$controller" --clean "$clean" --checkpoint "$run/final.pt" \
  --output "$run/eval_test" --split test --device cpu --batch 20

# 固定四场开发集
python scripts/m1_student_dagger.py evaluate \
  --controller "$controller" --clean "$clean" --checkpoint "$run/final.pt" \
  --output "$run/eval_dev" --split validation --per-count 1 --device cpu

# 对同一开发场景使用 oracle gripper 诊断
python scripts/m1_student_dagger.py evaluate \
  --controller "$controller" --clean "$clean" --checkpoint "$run/final.pt" \
  --output "$run/eval_oracle" --split validation --per-count 1 --oracle-gripper

# 小规模 RSI 局部诊断，每个可用 phase 取一个训练快照
python scripts/m1_student_dagger.py evaluate \
  --controller "$controller" --clean "$clean" --checkpoint "$run/final.pt" \
  --rsi-pool "$pool" --output "$run/eval_rsi" --steps 500

# 完整出生播放 C 对应双球开发场景
python scripts/m1_student_dagger.py play \
  --controller "$controller" --clean "$clean" --checkpoint "$run/final.pt" \
  --split validation --episode-id 588 --cpus 0

# 后续恢复所有训练状态，累计预算为原 elapsed 加新增时间
minutes=$(python -c 'import sys,torch; print(torch.load(sys.argv[1],map_location="cpu",weights_only=True,mmap=True)["elapsed_s"]/60+40)' "$run/latest/state.pt")
python scripts/m1_student_dagger.py train \
  --controller "$controller" --clean "$clean" --teacher "$teacher" --pool "$pool" \
  --resume "$run/latest" --output "${run}_continued" --max-minutes "$minutes" \
  --envs 1024 --collect-steps 8 --updates 4 --batch 2048 \
  --teacher-probability 0 --eval-every-minutes 5 --device cuda
```

测试评估仅用完整出生，Teacher 不接管。独立 oracle gripper 和 RSI 局部评估带明确字段，主评估使用 Student 自身夹爪。也可将 --clean 换为 20 条新测试集 `logs/m1_multiball/tracking_only_reward.yhbSXyol/novel_bank`。训练过程中每次开发集评估保存完整可恢复 checkpoint 和轻量 Student 权重，Best 按参考覆盖加权跟踪质量选择。各阶段失败和任务能力需在实际训练后分析。本轮保留 C 组原始训练及评估结果。
