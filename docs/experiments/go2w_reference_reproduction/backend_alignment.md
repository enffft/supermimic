# Go2W Blind 后端执行与物理对齐

2026-12-13 性能适配阶段。实验工作树基点为 `0a750fd314006c68e5d848063ab497c2450ea369`，训练参考固定在 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。入口从 Git archive 物化源码，在临时目录应用补丁，原参考 clone 检查无工作树修改。

训练使用 `artifacts/go2w_reference_reproduction/venv/bin/python`。实际加载 Torch 2.11.0+cu126、MJLab 1.6.1、MuJoCo 和 MuJoCo Warp 3.11.0、Warp 1.16.0。历史 conda 环境为 `/home/yifeiy/miniconda3/envs/go2_unilab`，同样提供 Torch、Warp，安装的 UniLab 1.5.9 指向工作区源码 `794c0bbd67771ac48407e084c0164c0e841bfd97`，UniSim Core 2.7.1，mjbatch-uni 0.2.5。conda 环境无 MJLab，参考 venv 借用其部分依赖。参考 venv 的 `pip check` 有既存的 rsl-rl-lib 5.4.2 缺 torchvision 项，本次训练、验证和评测入口均已运行；conda 检查通过。环境与驱动未改动。

| 机制 | 本机实现及适用边界 |
| --- | --- |
| UniLab 提交与等待 | `UniLab/src/unilab/base/torch_env.py` 的 `TorchEnv.step` 调用 `advance_physics`，读取后端 completion，在进入 `update_state` 前调用 `wait_before_read`。需要子步反馈时，每个反馈点也等待前一子步。当前训练执行接口是一体式 `step`。 |
| UniSim MJWarp 数据面 | conda `site-packages/unisim/backend/mjwarp/backend.py` 的 `step_tensor` 使用稳定 GPU ctrl buffer、设备物理步和 Event completion。稳定 Torch 状态 view 通过 DLPack 缓存并与 Warp data 共享存储。`_EventCompletionToken.wait_before_read(stream)` 插入 CUDA stream wait；无 stream 时等待 Event。后端另有批量 reset 与 state view，宿主快照按需发布。 |
| UniSim 原生 MuJoCo 与 mjbatch | `backend/mujoco/tensor_io.py` 的 packed 路径使用预分配的主机/Tensor packet，CUDA 控制、状态和 reset 需要拷贝及等待。`mjbatch/groups.py` 和 `_bindings.pyi` 提供同步 NumPy 批处理接口；已安装 native 扩展链接 `mj_step/mj_step1/mj_step2` 及 pthread，安装包未包含其 C++ 源文件。 |
| MJLab 数据面 | `mjlab/sim/sim_data.py` 的 `WarpBridge` 缓存零拷贝 `TorchArray`；写入使用 view 首次构造时缓存的 CUDA stream。当前 `Simulation.step/forward/reset` 提交 Warp 工作，reset 使用批量掩码。env 依次进行逐子步控制、物理、Manager termination 和 reward、事件、批量 reset、全批 forward、命令与观测。termination 和 reward 读取的派生量比最终 qpos/qvel 早一个子步，这是已对齐的参考相位。 |
| UniLab 跨 Stream 和 IPC | `rl/runtime/ipc/replay_pipelines/device.py` 与 `inference_ring.py` 使用写完及消费完 Event、槽的占用状态与策略版本来维护生产者和消费者。Go2W 同一轮依赖当前 Actor 与刚完成的 WM 参数，故本次保留单进程队列，避免引入策略快照延迟或提前读取 Replay。 |
| 物理 CUDA Graph | RTX 4070 SUPER 的驱动为 535.230.02，报告 CUDA 12.2。MJLab `sim.py` 和 UniSim MJWarp 后端均检查驱动至少 12.4 与 Warp memory pool。按本机条件物理图进入 eager 路径，保持框架兼容性检查。Torch 自身的 CUDA Graph 与物理图是独立能力，本卡的最小捕获和 Inductor CUDA 实测等待独占时段。候选新增学习图显式关闭 Inductor CUDA Graph，先验收普通编译核。 |

`--execution queued` 在 GPU 上让 Torch 使用 Warp 自有的显式 blocking stream。MJLab 创建零拷贝缓存时，TorchArray 写流与当前 Torch 及 Warp stream 采用同一个非零 CUDA 句柄。作用域覆盖环境创建、控制写入、物理、传感器读取、Replay 发布和销毁，入口与退出使用 stream Event 连接原 Torch 流。所有 Manager、资产、执行器、随机化和接触参数保持参考设置。

每轮先完成 Actor 真实动作推理和真实物理，再把包括首个碰撞终止标签的整条转移拷贝写入 Replay，然后按参考顺序做四次 WM 更新、H32 Actor BPTT、20 次 Critic 更新及一次 Target Critic 更新。环形空间的写入和读取顺序由当前 stream 保证，逻辑游标只有在提交所有字段的复制后才推进。紧接着的 learner 采样使用相同 stream，窗口使用物理采集顺序处理覆盖、reset 和终止掩码。动态 reset 与无效恢复、archive 接纳数、优化器有限性判定仍需若干 host verdict。

## CPU 固定动作带

同一 320 步动作带含静止、单腿正负扰动、同向四轮、差速、固定随机动作和最高级连续楼梯。18 个环境中 8 个为上下楼梯；首次 reset 前的楼梯接触样本 1,268，最大行进 3.817 m，非轮峰值力超过 10 N 的样本 21。编译后 MuJoCo 配置相同，腿和轮目标、控制量、执行力矩、关节和机身状态、接触、奖励、终止及截断的最大绝对差为 0。共享动作带生成的 WM 窗口和 Actor seed 全字段最大差也为 0，CPU Replay 环回和 archive 覆盖检查通过。 [固定动作带对照](data/acceleration_physics_cpu.json)

专项复现确认旧的默认句柄 0 使 MJLab 的缓存 writer 落在另一条 CUDA stream。修复后，320 步 GPU 动作带已跑完。原执行的 GPU 重复对照也会因接触归约出现后期轨迹差异，专项报告记录了最早偏离的环境和字段。独立 PyTorch Graph 探针通过，MJLab 物理 CUDA Graph 继续受驱动门槛限制。参考执行仍为 CLI 默认。 [CUDA 专项对拍](acceleration_debugging.md)
