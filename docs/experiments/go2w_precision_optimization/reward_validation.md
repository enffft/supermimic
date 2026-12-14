# 奖励与采样预检

本次只做 CPU 公式/配置预检和既有基线数据审计，没有创建仿真环境、运行 GPU 训练或测试更新后的策略。

## 轮速校准

运行 `tools/go2w_reference/audit_wheel_tracking.py` 检查已采集的 `vx_+0.300` 平地轨迹，去掉前 2 秒启动阶段，使用后 8 秒的 400 个控制采样点。数据来自 [representative_traces.npz](../go2w_precision_benchmark/data/representative_traces.npz)，完整文件 SHA-256 记录在结果 JSON 中。

- 命令 `0.3000 m/s`；机身前向均值 `0.27722 m/s`。
- 半径 `0.086 m` 对应理论轮速 `3.4884 rad/s`；四轮实测角速度均值约 `3.232–3.248 rad/s`。
- `+0.086 × wheel_omega` 与机身纵向速度的四轮 RMSE 为 `0.00076–0.00214 m/s`，相关系数 `0.9942–0.9995`；负号假设的 RMSE 约 `0.555–0.557 m/s` 且相关系数为负。
- 因而这份轨迹支持四轮使用正号；该样本显示轮速等效线速度和机身速度接近，二者都低于命令约 `0.02 m/s`。这是单一平地指令/种子下的关联证据，不能外推至侧移、转弯、低摩擦或楼梯，也不能单独证明奖励会带来改善。

## CPU 检查

在参考训练 venv 中从固定上游 archive 物化 V7 + 已有加速 patch + V8 patch，随后执行：

- `compileall` 检查物化的 `go2w_supermimic` Python 包；
- 精确速度匹配时 fine reward 与轮速 reward 正常，非平地类型会降低/关闭对应 reward；
- 累计误差精确跟踪为零；限幅状态保持 `0.10 m`，未限幅 Huber 目标对位姿增量仍有非零梯度；零命令和换向清零；
- 课程时间预算 `0.05/0.20/0.50 m/s -> 221/59/35 s`，普通平地保持 35 秒；
- 100,000 个合成命令在普通地形及楼梯分支均满足纵向/侧移/偏航非零幅值下限并处于 Stage 1 范围；
- Critic 迁移新增列置零、RunningNorm 新均值置零/方差置一；
- V7/V8 配置中 V7 原六级高度与 V8 前六级一致，V8 楼梯/平台/粗糙高度长度为 `8/10/6`，没有加入 V6 实验性奖励；
- 训练参数 JSON 可被 wrapper 与固定上游 trainer parser 正确解析。

以上不是完整的奖励一致性或物理验收。尚未完成的关键检查包括 GPU 固定动作带、真实 Manager 奖励对拍、H32 Actor 梯度/Adam 更新、Critic TD(lambda) 对拍、端到端环境 reset/Replay、World Model 高台接触预测及编译 graph 稳定性。完整短训与能力评测按当前指令暂缓。
