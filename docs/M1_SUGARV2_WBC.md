# M1 + Piper-X 特权策略与底层 WBC

开发分支为 `feat/sugarv2-m1-student`，基于 `ws_supermimic` 的 `5d59b4e` 建立独立 worktree。训练数据为 Ball Collection V3 的 30 条已审核示范，按场景及球数分层切为 18 条训练、6 条验证和 6 条测试。保留原 50 Hz 采样、M1 关节顺序及轮速。转换使用 SuperMimic 现有 FK 计算模型各跟踪连杆的参考状态。

每个 WBC 命令帧为 18 维，包括航向系底盘平移速度、世界系 Yaw Rate、机身高度与 Roll/Pitch、机身系 TCP 位置与线速度、TCP 朝向矩阵的前两列。机械臂线速度是机身坐标下相对位置的导数，在世界速度差上扣除机身角速度与末端力臂的叉积后转到机身系。窗口取当前及未来第 2、4、6、8 帧。底层用 SuperMimic 的 `Policy` 编码为 32 维 latent，decoder 接收 5 帧本体感知并输出 18 个关节位置目标和 4 个轮速度目标。模拟动作限幅采用 URDF 位置限位和 12 rad/s 轮速上限。正式命令与动作接口使用随机初始化训练的 WBC。

预训练模仿 V3 参考设定点，再以参考和模型混合控制收集 MuJoCo 状态进行 decoder 补训练。长跑使用直接物理 PPO 加参考设定点损失。上层特权原型以当前机器人、TCP、任务目标球和篮框相对状态预测 latent 和夹爪开度。上层原型的特权训练标签来自运动学参考，当前 WBC 物理环境包含机身和机械臂跟踪，物体位置仅作为靠近测试的静态目标。夹爪驱动、动态球交互及整段抓放仍待验证。

SUGARv2 提供分层控制、教师监督和学生实际访问状态蒸馏的参考。RoboDuet 提供 Go1/Go2＋ARX5 上底盘与末端协同控制的开源参考。SuperMimic 官方近期按 anchor 航向重对齐 body 速度跟踪目标的实现有助于统一运动目标的坐标系。ARX5 操作扩展可参考动态物体接触及成功判据。 [SUGARv2](https://arxiv.org/abs/2611.09266) · [RoboDuet](https://github.com/locomanip-duet/RoboDuet) · [SuperMimic 官方速度跟踪更新](https://github.com/HybridRobotics/supermimic/commit/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) · [ARX5 操作扩展](https://github.com/emoPointer/supermimic_manipulation)

短测使用 128 个环境运行 9 次 PPO 更新，并在六个留出场景上分别从抓取和释放前两秒初始化。两个窗口均无提前终止。抓取前窗口的学习 WBC 平均底盘速度误差为 0.039 m/s，平均机身系 TCP 位置误差为 0.146 m，速度误差为 0.794 m/s。释放前分别为 0.056 m/s、0.181 m 和 0.839 m/s。训练框架已完成更新、保存和独立复审，末端跟踪仍有明显误差。

以下命令使用 `supermimic` Conda 环境。每次运行输出到新目录。训练完成后脚本自动复审抓取前和释放前两个窗口。

```bash
export PYTHONPATH=src
dataset=/home/yifeiy/AMP-LOCO-M1/experiments/ball_collection_dataset_v1
python -m supermimic.sugarv2.references --dataset "$dataset" --output-dir logs/v3_refs
python -m supermimic.sugarv2.wbc --dataset "$dataset" --output-dir logs/wbc_pretrain --device cuda:0
python -m supermimic.sugarv2.refine --dataset "$dataset" --references logs/v3_refs \
  --initial-wbc logs/wbc_pretrain/wbc.pt --output-dir logs/wbc_refined
bash scripts/run_sugarv2_wbc.sh "$dataset" logs/v3_refs logs/wbc_refined/wbc.pt logs/wbc_smoke 1
bash scripts/run_sugarv2_wbc.sh "$dataset" logs/v3_refs logs/wbc_smoke/wbc_latest.pt logs/wbc_long 180
```

正式长跑目录为 `logs/sugarv2_m1_wbc_3h_20261128`。`run.json` 记录启动、预计结束及运行状态。`progress.jsonl` 记录末端和底盘跟踪误差。`wbc_latest.pt` 原子写入，每 20 分钟另存一份。`final_approach.json` 和 `final_place.json` 在长跑后生成。

## 直接采样近距命令训练

当前训练入口为 `supermimic.sugarv2.sampled_wbc`。底层 WBC 从随机初始化开始，直接在 MuJoCo 里用 PPO 学习跟踪底盘速度和机身系 TCP 位置、线速度。训练过程读取 M1 模型和关节限位。原先的示范轨迹用于保留抓放任务的参考数据。

命令为 9 维，依次是航向系底盘 `vx, vy`、世界系 `wz`、机身系 `TCP xyz` 及对应的 `TCP vx, vy, vz`。目标以站立时的收臂构型为中心，根据 Piper-X 关节小幅采样后的 FK 生成。采样检查关节余量、端点与中点自碰撞和目标位置，末端离名义 TCP 的最大距离为 0.115 m。TCP 在 1.2 s 内平滑过渡并同步生成速度命令。约 30% 的采样命令保持零底盘速度，其余命令在低速范围内渐进采样。当前名义机身高度为 0.39 m，最大底盘速度为 0.26 m/s 前后、0.07 m/s 横向和 0.22 rad/s 转向。

训练根据 TCP 位置与速度、底盘速度、机身高度与倾斜，以及动作平滑性和跌倒情况打分。每次训练完成后用不同种子的目标分别评估原地伸手与低速移动中伸手。一分钟短测中两组各 16 个环境，均无跌倒终止，原地平均 TCP 位置误差 8.0 cm，底盘平移速度 0.011 m/s。移动组的底盘速度平均跟踪误差为 0.093 m/s。

```bash
conda activate supermimic
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 10 ionice -c3 python -m supermimic.sugarv2.sampled_wbc \
  --output-dir logs/sampled_wbc_run --minutes 180 --num-envs 128 --steps 96
```

正式运行在 `logs/sugarv2_sampled_near_3h_20261128`。训练结束后写入 `validation.json`，每 20 分钟保留一份权重。到地面抓球、展开到远距目标、夹爪接触和上层学生策略均待后续验证。
