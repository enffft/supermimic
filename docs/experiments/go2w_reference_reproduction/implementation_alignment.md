# Go2W Blind 训练基线对齐

2026-12-13，参考项目 Blind V7，固定 SHA `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。本项目基线实现提交 `88e75ea`，后续验证工具和证据随本目录提交。运行器从参考 Git 对象解包指定的源码、素材和许可证到临时目录，应用本项目跟踪的补丁。原参考 clone 可直接运行并保持干净。上游 MIT 许可证和资产许可随解包保留。环境沿用 Python 3.12.15、Torch 2.11.0+cu126、MJLab 1.6.1、MuJoCo/Warp 3.11.0、Warp 1.16.0。 [入口](../../../tools/go2w_reference/train.py) · [取源逻辑](../../../tools/go2w_reference/reference_source.py) · [补丁](../../../tools/go2w_reference/aligned_training.patch)

| 范围 | 复用参考实现及核对值 |
| --- | --- |
| 物理和控制 | 作者资产，编译质量 19.126408 kg。仿真 5 ms，控制 20 ms。腿部位置 PD 的 Kp/Kd 为 [20,20,40]/[1,1,2]，动作幅值 [0.25,0.60,0.80] rad，力矩限幅 [23.5,23.5,45] N·m。轮速目标 ±35 rad/s，编译速度增益 2，力矩 ±45 N·m。轮半径 0.086 m，condim 3，摩擦 [0.8,0.02,0.001]，impratio 10。关节名称、目标映射、默认站姿和接触参数见实测数据。 |
| Actor | 5 帧 × 49 维，逐项排列的历史含上一动作与命令，ELU 256/128/64，16 维 tanh。RunningNorm 使用方差下限 1e-6 与归一化后 ±10 限幅，真实采集更新，想象与评测只读快照。 |
| WM | 38 + 16 + 16 + 7 + 273 = 350 维。512/512/512 SiLU。H8 自回归残差，局部位姿增量、轮触地、轮力和非轮碰撞。每步依参考实现重查地形。有效前缀和碰撞终止标签保持上游语义。 |
| Critic / Actor 目标 | 256/128/64，在线和独立 Target Critic，τ 0.02；采集时同步归一化，训练时 H32，γ 0.99，λ 0.95。Actor 对冻结 WM、Target Critic 的输入和生存概率求导。Critic 使用 detached TD(λ)，5 × 4 次 Adam。 |
| 采集、奖励和课程 | 原始 OU 0.15、相关系数 0.95。直接沿用 RewardManager、想象奖励公式及 0.02 秒缩放、Rolling Gate、地形和命令课程、reset、随机化与优先 Replay。速度误差、腿部惩罚、障碍进度、碰撞和终止分支沿用参考源码。 |

作者 MJLab/Warp CPU 后端固定动作带对拍共 18 个环境 × 320 个控制步。覆盖零动作、单髋/大腿正负扰动、同向轮驱、差速轮驱、固定随机动作和 20 cm 楼梯。8 个楼梯环境在首次 reset 前，于纵向 0.80–2.80 m 区间累计 1,268 个有轮接触的环境步。两组初始观测和 Actor 动作、后续关节目标、执行力矩、关节速度、机身状态、奖励、接触和终止最大绝对差均为 0。用于梯度检验的 Replay 含 2,010 个有效动力学步和 13 个掩码内碰撞正例。 [对拍](data/physical_alignment.json) · [采集工具](../../../tools/go2w_reference/capture_alignment.py)

## 公开权重能力

公开 40,000 轮完整 Blind PT 在新入口通过作者后端 **27/27**。停止、+0.30 m/s、−0.30 m/s、±0.20 m/s 侧移、±0.40 rad/s 旋转、20 cm 连续上楼及下楼，各 3/3。原报告的 18 项重测记录逐字段一致。侧移 ±0.20 m/s 的目标轴 RMSE 均值约 0.028/0.024 m/s。20 cm 上楼耗时 6.36–6.56 秒，下楼 6.08–6.36 秒。原生 MuJoCo 的跨后端侧移差异仍使用原报告中单独的评测结果。 [重测逐例](data/aligned_public_author.json) · [CSV](data/aligned_public_author.csv) · [原报告](reference_reproduction.md)

## 复现命令

从当前分支的工作区根目录运行，创建独立输出目录。`ref`、`py` 和历史环境的路径与前一份报告一致。 [环境](reference_reproduction.md)

```bash
base=/home/yifeiy/ws_go2_unilab
ref="$base/go2w-supermimic-reference"
artifact="$base/artifacts/go2w_reference_reproduction"
py="$artifact/venv/bin/python"
pt="$ref/logs/go2w_terrain_v7_40000/model_40000.pt"
out=$(mktemp -d "$artifact/alignment-$(date +%Y%m%d-%H%M%S)-XXXX")
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_CACHE_PATH="$artifact/cache/warp_cpu" MUJOCO_GL=egl
"$py" -B tools/go2w_reference/capture_alignment.py --reference "$ref" \
  --checkpoint "$pt" --output "$out/original_fixture.pt"
"$py" -B tools/go2w_reference/capture_alignment.py --reference "$ref" --aligned \
  --checkpoint "$pt" --action-tape "$out/original_fixture.pt" --output "$out/aligned_fixture.pt"
"$py" -B tools/go2w_reference/capture_alignment.py \
  --compare "$out/original_fixture.pt" "$out/aligned_fixture.pt" --output "$out/physics.json"
"$py" -B tools/go2w_reference/evaluate.py --aligned --reference "$ref" --checkpoint "$pt" \
  --output "$out/public_author" --select stop forward_+0.30 backward_-0.30 \
  lateral_+0.20 lateral_-0.20 yaw_+0.40 yaw_-0.40 up_L5 down_L5
```
