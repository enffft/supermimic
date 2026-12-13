# Go2W Blind 加速专项故障排查

2026-12-13，当前分支 `experiment/go2w-reference-reproduction`。缺陷复现基点 `2fd5cf5e32882d6fa285f39b56ecb37b1f37ff24`，修复提交 `4c632d97ddb8128ed0609ed4413118984d94eba0`，固定参考源码 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。运行元数据记录实际代码文件哈希。全部新增运行存于本机 `artifacts/go2w_reference_reproduction/acceleration-debug-tyWS2Jc8`，历史 checkpoint、数据和原参考 clone 未修改。

## 在线 WM loss

从同一个公开权重派生的混合地形 checkpoint 恢复，使用 2,048 个环境、seed 0、相同 Actor、WM、Adam、地形等级和命令课程，保留 300 轮预热。下表记录 Actor 尚未更新时的最后一次 WM 更新。四组均使用 FP32，沿用 imagination 编译配置。

| 组 | 执行 | 额外编译 | 第 16 轮 WM loss | 第 32 轮 WM loss |
| --- | --- | --- | ---: | ---: |
| A | reference | imagination | 0.10850 | 0.08509 |
| B | 原 queued | imagination | 1.79233 | 1.34505 |
| C | reference | wm | 0.11283 | 0.08720 |
| D | 原 queued | wm | 0.55086 | 0.65206 |
| 修复后 | queued | wm | 0.10868 | 0.08656 |

关闭 WM 编译后，原 queued 仍复现异常。开启 WM 编译、保留参考执行时，各项损失量级一致。异常随真实执行路径出现，且早于 Actor、Critic 更新。原 B 与 D 之间的不同幅度来自各次运行实际写入的数据，不能用各自的在线 loss 比值评估固定形状 WM 的数学等价性。

最小复现直接使用已安装 MJLab 的 `TorchArray`。让 Torch 写入共享 Warp Array，随即运行 Warp kernel 和 Torch 零拷贝读回。旧路径将 Warp 绑定到 Torch 默认 stream handle 0。MJLab 随后用 `torch.cuda.ExternalStream(0)` 包装它，实测返回了非零的 Torch 池 stream。CUPTI 记录 GPU stream 14 执行 Warp kernel 及 Torch 读操作，stream 21 执行 `TorchArray.__setitem__` 对应的写 kernel。64 批中 62 批读到了旧值，每批 65,536 元素。参考桥接与修复后的桥接均为 0 批错误。修复后 Torch、Warp 及缓存的 writer 共同使用 Warp 已有的显式 blocking stream。 [流顺序复现与原始统计](data/acceleration_debug_summary.json)

同一竞争会影响控制和 reset 写入。原 queued 物理轨迹、接触目标及随后 Replay 样本因此发生变化。把这条启动路径做全局阻塞时，在线 WM loss 第 16 / 32 / 48 轮恢复到 0.10842 / 0.08480 / 0.08983。修复后无需全局阻塞，同一诊断配置第 16 / 32 / 48 / 80 轮分别为 0.10719 / 0.08769 / 0.08676 / 0.10365。 [在线数据](data/acceleration_debug_training.csv)

详细记录含第 1、2、4、8、16、32 轮的 RunningNorm 数组、loss 各组成项、分母、样本来源与预裁剪梯度范数。前四轮 Replay 尚未凑齐 H8，WM 更新计数为 0。参考和修复组在第 8/16/32 轮均有 4/36/100 次 WM 更新，末次 Batch 的有效动力学步数均为 16,384，样本按 uniform/priority/rare/success 为 1,280/512/256/0。第 32 轮 dynamics loss 分别为 0.07849 和 0.07722，input normalizer count 都为 163,786,880。 [逐项预热日志](data/acceleration_debug_warmup.json)

带组件观测的复测在首个 WM 更新轮即第 8 轮看到异常。A/B/C/D 的 WM loss 分别为 0.18603 / 0.91617 / 0.18596 / 2.42884，其中 dynamics loss 分别为 0.17561 / 0.90219 / 0.17564 / 2.41114。该轮四组有效动力学位置及四种采样来源的计数均相同，主要差距来自动力学残差。

另存原 queued 的前 40 个真实 Batch，和参考采集各取其中 5 个。固定使用同一组参考 WM 参数与 RunningNorm，分别在 eager 与 compiled 上评分。参考 Replay loss 为 0.1275–0.1519，原 queued Replay 为 2.9480–5.0641，两边有效位置和采样来源计数相同。在同一个 Batch 内，切换编译的最大 loss 差是 9.54×10⁻⁷。把异常 Replay 送给原版 eager WM 已足以复现高 loss。 [锁定模型与交换 Replay 的对照](data/acceleration_debug_cross_replay.json)

## CUDA 710

历史的训练第 50 轮在 Warp 凸体碰撞缓冲申请处观察到 CUDA 710。独立进程用 18 环境、320 步固定动作带复现同类错误。该复现只有 MJLab 采集与 Replay 写入，无 learner 或 Inductor 图。未加额外同步时，CUDA 错误在第 2 个控制步的 Warp API 调用中被观察到。只在缓存 writer 完成一次写入后等待它，第 7 个控制步在物理提交前失败，Python 栈指向 `mjlab/entity/data.py:222` 的 `self.data.ctrl[env_ids, global_ctrl_ids] = ctrl`。控制数组形状为 [18, 16]，此处 `env_ids` 为全选 slice。Torch 默认流生成的 `global_ctrl_ids` 是这次 CUDA indexed write 唯一的张量索引，另一个 stream 上的 writer 缺少先行依赖。最早执行断言的是 PyTorch `ATen/native/cuda/IndexKernel.cu:111` 的索引上下界检查。Warp 后续报告的是已损坏 CUDA context 上的错误。 [写控制栈和实际断言](data/acceleration_debug_cuda_error.txt)

同种子和故障配置下使用 `CUDA_LAUNCH_BLOCKING=1 TORCH_SHOW_CPP_STACKTRACES=1`，原实现完整运行 80 轮，固定动作带也跑完 320 步。全局阻塞改变了发生错误的调度条件。另一项旧路径对照只在缓存 writer 两侧用 Event 连接索引生产与后续物理读取，也完成 320 步。应用正式修复后，以原同步诊断参数在正常异步模式成功越过第 50 轮并完成第 80 轮。同一套二进制在两种显式依赖下恢复稳定，问题定位在本项目的异步集成。历史第 50 轮的检测点与独立复现定位点分开记录。

`ordered_physics` 现在在环境构造前进入 Warp 自有的非零 blocking stream，对 Python/Torch 侧使用该 stream 的外部包装。入口用 Event 依赖先前 Torch 生产工作，正常退出时原流等待本次提交。环境创建、缓存视图、控制、物理、传感器、Replay 和学习共享该流，保留 MuJoCo Warp 临时 buffer 所依赖的 blocking stream 生命周期。拒绝零句柄或非 blocking Warp stream；此路径无需每步全局同步。保守路径继续使用原 MJLab 设置。

## 依赖排查

保留实际训练 venv `artifacts/go2w_reference_reproduction/venv`。其 `pyvenv.cfg` 启用 `include-system-site-packages`，基础 Python 是 `/home/yifeiy/miniconda3/envs/go2_unilab`，版本 3.12.15。Torch 2.11.0+cu126、Triton 3.6.0、MuJoCo 3.11.0、MuJoCo Warp 3.11.0 和 Warp 1.16.0 从 conda 载入。MJLab 1.6.1 从 venv 载入，UniLab 源码版本 `794c0bbd67771ac48407e084c0164c0e841bfd97`、本地安装版本 1.5.9，UniSim Core 2.7.1。MJLab 依赖约束包含 MuJoCo 与 MuJoCo Warp 的 `~=3.11.0` 和 Warp `>=1.14.0`，Torch 对 Linux Triton 固定为 3.6.0。

实际加载 `/usr/lib/x86_64-linux-gnu/libcuda.so.535.230.02`，Driver API 返回 12020。Torch 加载 conda 下 `nvidia/cuda_runtime/lib/libcudart.so.12`，Runtime API 返回 12060，Inductor 由同一个 PyTorch 包提供。Warp 日志为 Toolkit 12.9 / Driver 12.2。参考 venv 的 `pip check` 只报告原有的 rsl-rl-lib 缺 torchvision 项，conda 环境通过。完整 Conda 环境清单、两套 `pip freeze` 和包位置保存在本机运行目录。相同二进制组合在修复前后完成了配对复现，因此无需克隆或新建环境，也无需修改系统 CUDA、驱动或物理依赖。 [环境与依赖证据](data/acceleration_debug_summary.json)

## GPU 物理与 Replay 对拍

公开权重的 18 环境固定动作带运行 320 个控制步。参考对参考重复运行与修复对参考，初始观测、初始动作和整条预生成动作带完全一致，首两步关节目标、控制量、接触、奖励和终止完全相同。两种对照的首个大于 10⁻⁶ 的接触差异都在零基步 2、环境 7、接触通道 7，参考重复差 7.63×10⁻⁶ N，修复对照差 1.14×10⁻⁵ N。参考重复本身在零基步 41 出现首个终止差异；修复对照在步 140 出现首个终止差异。三条轨迹累计终止数分别为 65、67、67。碰撞和约束路径包含 GPU 原子归约，真实多接触轨迹的逐元素严格等价未成立。对同一批原始 Replay 数据另行比较采样与更新，避免把后续各自 reset 后的数据当成同一个样本。 [逐字段首差与最大差](data/acceleration_debug_tapes.json)

扩展对拍确认 GPU 初始 qpos/qvel、编码器偏置、动力学 context 和场地类型/等级逐元素一致。修复流程全程使用同一个非零句柄，ctrl/qpos 的缓存 writer 与真实执行一致，ctrl 为零拷贝视图。扩展组中首个超过 10⁻⁶ 的 Replay history 差异在零基步 4、环境 5，RunningNorm context 输入差异在步 8、环境 7。首个 Replay valid 与 reset 掩码差异同时出现在步 124、环境 16。两组接触数峰值均为 75，已配置的全批接触及 CCD 缓冲容量均为 2,304。原模型及物理配置核对一致。 [扩展采集记录](data/acceleration_debug_tapes.json)

CUDA 环形 Replay 测试反复覆盖 12 槽，分别检查空 archive 和容量为一的 rare/success archive。候选与参考的普通与优先样本、所有采样索引、两个 archive 的内容和游标、动作/端点/reset 时间对齐，以及 CPU/CUDA RNG 均完全一致。 [Replay 断言结果](data/acceleration_debug_full_actor.json)

## 完整 Batch 数值验收

从参考 GPU 在线采集保存连续 40 个 2,048×H8 Batch、每次更新使用的 RunningNorm，以及第一步前相同的 WM/Adam 状态。两侧按照同样的窗口顺序独立更新，40/40 通过既有 FP32 梯度门槛。最大原始梯度相对 L2 为 7.57×10⁻⁵，最小余弦为 0.9999999979，裁剪后最大相对 L2 为 6.53×10⁻⁵。最大 loss 差 6.26×10⁻⁷，参数最大绝对差 1.79×10⁻⁷，Adam step 完全一致。原版采用独立动力学和碰撞分母，样本计数与首个碰撞标签计数对拍一致。

隔离对照使用真实满批、真实碰撞及异长前缀、屏蔽非有限接触/碰撞标签、全无效动力学但保留首步碰撞标签、全无效动力学及碰撞标签五组，5/5 通过。全无效组保留原路径中缺席梯度的参数。八步逐项记录地形 scan、状态、pose delta、累计 pose 与碰撞预测。跨隔离组的最大绝对差为 4.89×10⁻⁵（scan）、3.34×10⁻⁵（状态）和 8.14×10⁻⁸（pose delta）。独立动作带留出集含 15,450 个有效位置和 230 个正碰撞标签，连续更新后的两侧状态 RMSE 为 0.48637104 / 0.48637097。 [完整 WM 记录](data/acceleration_debug_full_wm.json)

CUDA Actor 有效批 4,096、微批 1,024、H32。原始和裁剪后 Actor 梯度相对 L2 分别为 4.84×10⁻⁵ 和 4.86×10⁻⁵，原始梯度余弦 0.9999999988；Critic TD target 相对 L2 为 3.01×10⁻⁷。WM/Actor/Critic 更新 1/1/20，Target Critic 更新一次。非有限 loss 和有限 loss 的非有限梯度都正确跳过 Adam，历史动量保持原值。 [完整 Actor、Critic 与 Adam 对照](data/acceleration_debug_full_actor.json)

## 正式尺寸的性能复验

同一混合地形 checkpoint 的参考及修复组各完成 650 轮，预热 300 轮，正式备选算子及 batch 固定。吞吐取同样的 347 个稳态样本，关闭重度 profiler 与 `CUDA_LAUNCH_BLOCKING`。两组各执行 2,572 / 350 / 7,000 次 WM / Actor / Critic 更新，均未跳过非有限更新，各恢复一个无效环境。

| 模式 | 真实 transitions/s | 想象 transitions/s | 整卡采样峰值 | PyTorch allocated / reserved | 终点 WM loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 保守 FP32 | 3,377.4 | 216,156 | 7,110 MiB | 3,298 / 3,386 MiB | 0.3001 |
| 修复 queued + 全学习编译，FP32 | 4,292.0 | 274,686 | 7,067 MiB | 3,263 / 3,344 MiB | 0.2906 |

本次同机配对提速 27.1%。按稳态速率计算，保守配置 40,000 / 80,000 轮约需 6.74 / 13.48 小时，修复候选约需 5.30 / 10.60 小时，另计编译、保存和评测。速度依赖后续课程的地形构成。 [阶段计数和显存](data/acceleration_debug_summary.json)

最高等级初始地形续训 650 轮，末尾地形等级均值 4.823、最高 5。稳态 4,210.7 transitions/s，整卡峰值 7,068 MiB，4 次无效环境恢复。正式尺寸 seed 0 从零训练完成 1,000 轮和 2,048,000 条物理转移，实际 WM/Actor/Critic 更新 3,972/700/14,000，700 次 Target Critic 更新，稳态 4,246.5 transitions/s，整段约 423.4 s。混合和高地形修复组在第 320–400 及 500–650 轮采样的 PyTorch reserved 均为 3,344 MiB，从零组在第 750–1,000 轮稳定在 3,318 MiB。两组无 CUDA 710 和非有限更新跳过，从零组无无效环境恢复。MuJoCo Warp 在部分运行中打印了 EPA horizon 警告，保留原物理设置。压力结果限定于本次运行长度。 [压力测试样本](data/acceleration_debug_training.csv)

公开 40,000 轮 Blind checkpoint 在修复后的 CUDA 入口通过 **27/27**。停止、前进、后退、正负侧移、正反偏航、20 cm 连续上楼和下楼各 3/3，使用原时长、阈值和固定种子。侧移 +0.20 / −0.20 m/s 的目标轴 RMSE 为 0.02743 / 0.02419 m/s；上楼 6.28–6.54 s，下楼 6.14–6.20 s。结合本次完整尺寸梯度、续训、压力和从零验证，当前依赖组合下的修复候选满足正式长训前的验收条件。生产用原正式配置叠加显式 queued 与全学习编译，保守入口仍可直接回退。 [公开权重逐例](data/acceleration_debug_public_gpu.json)

## 复现入口

在项目根目录执行，输出使用新目录。CUDA 诊断与完整时序分别运行。

```bash
base=/home/yifeiy/ws_go2_unilab
ref="$base/go2w-supermimic-reference"
artifact="$base/artifacts/go2w_reference_reproduction"
py="$artifact/venv/bin/python"
pt="$ref/logs/go2w_terrain_v7_40000/model_40000.pt"
cfg=tools/go2w_reference/blind_training_config.json
resume="$artifact/acceleration-lj9UiL53/terrain_mixed.pt"
fixture="$artifact/alignment-20261213-152159-przW/aligned_fixture.pt"
out=$(mktemp -d "$artifact/acceleration-recheck-XXXXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$out/inductor" WARP_CACHE_PATH="$artifact/cache/warp"
unset CUDA_VISIBLE_DEVICES CUDA_LAUNCH_BLOCKING
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
"$py" -B tools/go2w_reference/validate_stream.py --execution queued \
  --output "$out/stream.json" --trace "$out/stream_trace.json"
"$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
  --profile "$out/capture.json" --profile-every 0 --debug-wm --capture-wm-batches 40 -- \
  --resume "$resume" --iterations 40032 --save-interval 40032 --output "$out/capture"
"$py" -B tools/go2w_reference/capture_alignment.py --reference "$ref" --aligned --device cuda:0 \
  --checkpoint "$pt" --action-tape "$fixture" --output "$out/physics_reference.pt"
"$py" -B tools/go2w_reference/validate_wm.py --reference "$ref" \
  --capture "$out/capture" --holdout "$out/physics_reference.pt" --output "$out/full_wm.json"
"$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
  --profile "$out/repro.json" --profile-every 8 --profile-stages --execution queued --compile-learning all -- \
  --resume "$resume" --warmup 16 --iterations 40080 --save-interval 40080 --log-interval 16 --output "$out/repro"
"$py" -B tools/go2w_reference/evaluate.py --aligned --reference "$ref" --device cuda:0 --execution queued \
  --checkpoint "$pt" --output "$out/public_gpu" \
  --select stop forward_+0.30 backward_-0.30 lateral_+0.20 lateral_-0.20 yaw_+0.40 yaw_-0.40 up_L5 down_L5
```

正式候选入口使用同一个 venv 和正式配置。去掉 `--execution queued --compile-learning all` 可回到保守 FP32 路径。此次验收停在短训和续训，未运行以下长程命令。

```bash
"$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
  --profile "$out/formal.json" --profile-every 0 --execution queued --compile-learning all -- \
  --output "$out/formal"
```
