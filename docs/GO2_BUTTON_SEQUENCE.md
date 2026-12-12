# Go2 行走、搭墙和按键微调

使用原双头 1165 权重，保留接触前切换。冻结行走分支及共享 Actor 特征，训练 Mani 分支和 Critic，Mani 初始探索标准差缩至原值的 55%。每轮最多三个 epoch，任一分支 epoch 平均 KL 超过 0.03 则跳过剩余 epoch。控制周期 20 ms，物理子步 2 ms。

按键是混合控制。完成连续 1 s 的稳定双前足搭墙后，记录足端位置和支撑目标，逐渐伸展支撑腿，再用机身坐标系前腿逆运动学抬脚、跨过相邻按钮并压入目标。动作历史使用实际下发的关节目标。按键阶段需要仿真中的机身位姿、目标几何和接触反馈，单独导出 Actor 不包含按键控制器。

- attempt 表示进入按键阶段。指定足触发必须在同一物理子步检测到目标位移 ≥2.5 mm、有效足端接触、另一前脚支撑和两后脚着地。提前碰盖、其他脚碰盖、相邻按钮接触、非足端碰撞均会使该回合失去资格。
- press 为干净回合的有效按压。release_rebrace 还要求按钮回弹至位移 <0.5 mm，回撤至少 0.7 s 后重新稳定双足支撑连续 0.5 s。没有训练下墙离开。指标按已结算回合统计，结合 episodes 看，空窗口记录为 0。
- 训练起始坡度均分 15、20、30、40°。保留环境索引能被 4 整除的世界作为固定坡度练习，其余每两次有效按压且重新搭稳升一级，最高 90°。沿面高度参数 0.75 m，默认左前脚，使用真实按钮弹簧和相邻按钮。训练晋级与单独评估均从站姿开始。
- 旧模式默认行为保留。新训练从旧权重重新建立优化器，继续本轮需使用新 checkpoint 的 --resume。按键使用仿真混合控制，不用于直接实机部署。

## 启动与复测

在仓库根目录的 go2_unilab 环境中运行。训练命令用于全新目录，已有后台任务时不要重复启动。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2
RUN=logs/go2_button_1165_120min
CLI=supermimic.push_elevator.ppo_dual_head_cli
python -m "$CLI" train --button-sequence --init-model logs/go2_ppo_dual_head_240min_fresh/checkpoint_001165.pt --envs 4096 --minutes 120 --log-dir "$RUN"
python -m "$CLI" evaluate "$RUN/checkpoint.pt" --slope 30 --envs 32 --seconds 10 --include-worlds
python -m "$CLI" evaluate "$RUN/checkpoint.pt" --loco --envs 8 --seconds 5
python -m "$CLI" play "$RUN/checkpoint.pt" --slope 15 --reset near --envs 32 --world 0 --until-done
```

微调前 CPU MuJoCo 确定性 10 秒回放，以下为完成按键和重新搭稳且全程干净的回合数。每格 32 个世界，近起点用于控制器调参，不代表独立测试集。近起点可以直接进入 Mani，中距离要经过行走接管。

|坡度|近起点|中距离|
|---|---:|---:|
|15°|16|0|
|30°|13|4|
|40°|0|0|

比较微调前后时用 checkpoint_000000.pt 和后续编号权重分别跑上述评估，另加 --sample-actions 核查探索噪声。优先检查碰撞、错误按键和中距离成功率。当前没有垂直墙面成功的结论。
