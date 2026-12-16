# 150k续训准备与最终验收

## 结论

150k训练配置、130k完整恢复点、命令行和保存预算已核对。24项检查中21项通过，3项为部分通过；部分项是实际物理覆盖尚不均匀，不是奖励计算、Replay时序或Checkpoint恢复故障。训练准备就绪，正式训练尚未启动，等待用户明确开始指令。

本轮只扩展16cm及以下的全向/启停任务分布，并修复、验证诊断路径。Actor、World Model、Critic结构，双尺度Huber参数、镜像权重、积分公式及现有地形相关奖励参数均保持不变。

## 地形采样调整

- 实际高度不超过16cm的楼梯和平台统一采用纵向/侧移/旋转/混合 `60/15/15/10%`；20cm及以上保持 `90/0/0/10%`。
- 12–16cm障碍动态启停资格打开，20cm及以上保持关闭。启停概率20%，运动和停车时长均为2–5秒。
- 进入前缀保持0.4m/s、4秒；实际物理验证中30/30次完成。16cm平台改为8秒前缀后同样完成，其他平台与楼梯仍按4秒执行。
- 长期保留环境总预算仍为10%。楼梯/平台内部一半保留2–8cm，一半保留12–16cm；源130k课程状态在12/16cm的上楼、下楼和平台共422个环境。
- 函数实抽覆盖39种地形组合：12–16cm profile为60.07/15.04/14.86/10.04%，20cm以上profile为89.70/0/0/10.30%。低速锚点比例实测49.68%，与50%目标一致。

真实物理接触不是每个高度/模式都同样充分。12cm上楼侧移、下楼两模式、平台两模式获得复杂接触帧；本次上楼yaw验证环境被reset课程调到8cm，因此没有可用的12cm上楼yaw物理覆盖证据。16cm平台yaw复杂接触比例为30.5%（322/1300帧位于平台顶面），低于同高度上楼、下楼和平台侧移。它们会保留为续训观察项。

## 启停积分时序

新的事件中心trace取代旧的128行初始化trace。旧trace全部来自step 31601，只有`resume_motion`，没有运动转停车、持续停车和重新启动记录。

本次冻结网络的128环境物理验证运行1300控制步，记录44,200个transition并压缩为6,856行事件trace；未执行优化器更新。Trace从实际Reward调用取得命令、位姿、前一位姿及积分更新前后状态：

- `motion_to_stop` 105次，`stop_to_motion` 126次；运动切停车只重置一次。
- 2,665/2,665个持续零速trace帧均产生正积分loss和非零积分状态更新。
- Reward路径输入复算积分更新及loss的最大差均为0；Replay命令、Reward命令和运动参考状态最大差均为0。
- Episode初始化参考位姿差为0。Reward使用的MJLab派生位姿与外层bridge读取最大差5.335mm；基于bridge前后位姿的非终止预测差最大4.150mm。该差异来自MJLab在物理积分后更新派生运动学时滞后一物理子步。包含auto-reset终止样本的原始预测差另为0.284m，因为返回的是新Episode位姿，不是终止后的位姿；它不作为同一transition的误差判断。

完整字段保存在`data/command_transition_trace.csv`及`data/motion_trace_validation.json`。

## 镜像物理验证

固定Go2W MJCF上的非对称关节构型，经正向运动学计算后，FL↔FR、RL↔RR轮体位置的左右反射残差为0m。髋关节镜像时取反；大腿、小腿和轮速在左右互换后保持符号。未修改MJCF、镜像适用范围或0.2损失权重。此前2048环境短训的加权镜像梯度为Actor主梯度的4.99%，有效样本率13.55%。

## 150k正式训练配置

配置文件：[precision_omnidirectional_training_config.json](../../../tools/go2w_reference/precision_omnidirectional_training_config.json)。运动优化配置：[precision_optimization_config.json](../../../tools/go2w_reference/precision_optimization_config.json)。

- 源Checkpoint：`/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/structured_precision_joint_20261216T053000_seed0/model_31600.pt`
- 源manifest：逻辑Actor iteration 130000、global iteration 31600、Actor optimizer更新25000；SHA256 `85d7b21126798240739b88a854e013ee2bd9f450024380fb85a2da7c5a92dc9d`。
- 目标：新增20,000次有效Actor更新，总有效更新45,000，逻辑Actor iteration 150,000；内部iterations=51,900，含300步Replay warmup。
- 源Checkpoint的`joint_actor_origin_updates=0`保留累计有效更新计数25k；没有`actor_stage_origin_updates`时加载器以Actor optimizer步数25k建立新阶段起点，不继承旧阶段年龄。学习率按新阶段年龄独立调度：首步`3e-8`，1k步`2.985e-5`，5k/10k/15k/20k步分别`2.649e-5`、`1.8e-5`、`9.515e-6`、`6e-6`。
- 保存点映射：内部step 36,900/41,900/46,900/51,900对应逻辑135k/140k/145k/150k。manifest记录逻辑迭代、阶段局部更新、有效联合更新、Actor optimizer步数、阶段起点、学习率和SHA256。
- 保持2048环境、H8 WM、H32 imagination、FP32 queued、fixed-shape compiled WM、compiled imagination/Critic/Lambda Returns及此前吞吐机制。
- 以此前3214 transitions/s估算，20k更新约3.6小时，实际耗时随GPU负载变化。
- 输出目录：`/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/omni_precision_joint_20261216_seed0`，当前不存在。

仓库根目录可执行命令如下；本轮没有执行：

```bash
base=/home/yifeiy/ws_go2_unilab
artifact="$base/artifacts/go2w_reference_reproduction"
run="$artifact/training/omni_precision_joint_20261216_seed0"
"$artifact/venv/bin/python" tools/go2w_reference/train.py \
  --reference "$base/go2w-supermimic-reference" \
  --aligned \
  --config tools/go2w_reference/precision_omnidirectional_training_config.json \
  --profile "$run/profile.json" \
  --profile-every 0 \
  --execution queued \
  --precision fp32 \
  --compile-learning imagination \
  --optimization-config tools/go2w_reference/precision_optimization_config.json \
  --imagination compiled --
```

## 24项验收

状态及证据同步保存在[`data/final_training_readiness.json`](data/final_training_readiness.json)。

| # | 项目 | 状态 | 证据摘要 |
|---:|---|---|---|
| 1 | 16cm及以下全向命令 | PASS | 39种组合；12–16cm采样60/15/15/10 |
| 2 | 12–16cm专项启停 | PASS | 高度资格与物理停车/恢复事件均覆盖 |
| 3 | 20cm以上分布 | PASS | 90/0/0/10，动态启停关闭 |
| 4 | 进入前缀 | PASS | 30/30完成；16cm平台8秒 |
| 5 | 12cm实际接触覆盖 | PARTIAL | 上楼yaw被课程reset到8cm；其他方向/地形有覆盖 |
| 6 | 16cm实际接触覆盖 | PARTIAL | 平台yaw顶面接触30.5%，其余覆盖较高 |
| 7 | 低/中等级长期覆盖 | PASS | 总保留10%；拆为低/中各5%；源Checkpoint有422个12/16cm环境 |
| 8 | 动态启停生命周期 | PARTIAL | 完整循环已有；一个16cm平台yaw Episode先结束，后续Episode完成循环 |
| 9 | 非穿越课程隔离 | PASS | 只有纵向穿越纳入障碍成功率 |
| 10 | 非穿越timeout | PASS | 普通Episode时间预算生效 |
| 11 | 移动转停车积分 | PASS | 105次真实切换，单次参考重置 |
| 12 | 持续停车积分 | PASS | 2665/2665帧持续累计并计算loss |
| 13 | 停车后重启及Replay | PASS | 126次重启；Replay状态与Reward输入一致 |
| 14 | 初始化差异定位 | PASS | 初始化误差0；子步位姿采样差单独解释 |
| 15 | Reward命令与Replay | PASS | 最大差0 |
| 16 | MJCF镜像FK | PASS | 左右反射位置残差0m |
| 17 | 网络和核心奖励 | PASS | 架构、Huber、镜像、积分及姿态参数保持 |
| 18 | 编译配置 | PASS | 与上一轮2048、140次有效更新证据一致 |
| 19 | 130k源权重 | PASS | manifest、SHA256及物理验证加载通过 |
| 20 | 150k有效更新预算 | PASS | 新增20k；总45k；逻辑150k |
| 21 | 阶段学习率 | PASS | 7个阶段点按配置公式复核 |
| 22 | 四个保存点 | PASS | 135k/140k/145k/150k映射明确 |
| 23 | 正式CLI | PASS | 参数和配置解析已核对；输出目录为空 |
| 24 | 长训未启动 | PASS | 正式启动命令尚未执行 |

GPU当前没有本项目训练进程；显存和利用率会随桌面显示任务变化。只有收到明确开始指令后才启动新增20,000次有效Actor更新。
