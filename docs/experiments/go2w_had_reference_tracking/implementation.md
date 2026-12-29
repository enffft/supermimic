# Go2W 的 HAD 动力学后端

本实验从平地参考策略 `model_21673.pt` 开始。该权重来自 21,673 次全局迭代、21,373 次 Actor 更新的 5 小时实验。Actor 仍使用 265D 本体历史与速度命令，加 5D Estimator 反馈，输出 12 路腿关节位置动作和 4 路轮速动作。运动库 manifest 有 431 条，训练仍使用原有专家库验收、命令包络、H32 相位匹配、关节及轮速损失和 Critic 的 TD(λ) 定义。基线源码沿用原训练的 aligned source，固定上游 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。

## 接触求解器反向传播

MuJoCo 的 Newton 接触解在连续接触分支满足 `g(a, θ) = 0`。HAD 先反传积分得到加速度余切，再解 `Hᵀλ = ∂L/∂a`，其中 `H = ∂g/∂a`，最后将 `−λᵀ ∂g/∂θ` 与积分产生的直接梯度相加。接触的距离、法向及雅可比在有效接触分支上可微。碰撞检测决定的离散接触集合以及摩擦状态切换仍会造成导数不连续。正向 Newton 或线搜索提前结束时，隐式梯度也可能偏离有限迭代算法的导数。第三方 G1 对拍使用 50 次迭代，Go2W 保留原来的 10 次 Newton 上限和 20 次线搜索上限。每组有限差分需要单独检查扰动尺度和接触模式。[MuJoCo Warp PR #1535](https://github.com/google-deepmind/mujoco_warp/pull/1535) · [作者技术报告](https://etaoxing.com/reports/diff_mjw/diff_mjw.html) · [闭环 JAX 接口](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/envs/g1_warp_jax.py) · [方向导数基准](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/bench_grad_g1.py)

PR 引用的 arXiv:2404.02887 当前版本题为 *Learning Deployable Locomotion Control via Differentiable Simulation*。该论文讨论可部署的可微接触训练，对其迭代求解器梯度的处理与本实验所用的 MJWarp IFT 伴随有区别。上段的实施依据为 PR 数学说明及作者的 MJWarp 技术报告。[论文](https://arxiv.org/abs/2404.02887)

## Go2W 积分与训练接入

- `had_physics.py` 在 PyTorch 的自定义 autograd 子步里保存广义位置、速度、求解器 warmstart、时间、外力和控制目标。反向在相同 CUDA stream 上恢复输入，重新执行一次 out-of-place Warp 子步，再用 Tape 将余切还给 `qpos`、`qvel`、`ctrl`。四个 5 ms 子步通过这些张量保持同一条控制步梯度链。warmstart 仅用于正向求解。
- 12 路腿关节先按 MJLab ActionTerm 的比例、默认关节偏置和编码器偏置转成位置目标。4 路轮动作经过既有比例和限幅得到速度目标。MuJoCo 内置执行器在每个子步重新依据位置和速度算力并限幅。HAD 的 VJP 保留这部分状态依赖。
- HAD 路径在 Replay 写入前同步保存实测物理快照。采样时沿用 Replay 的索引、观测历史、上一动作、Estimator 恢复逻辑、参考 ID 与帧、参考原点、累计误差和相位提示。每个微批按采样环境 ID 复制训练启动时的模型随机化字段。普通 WM 模式继续走原来入口。
- Actor rollout、折扣、相位窗口辅助损失、镜像项和 Critic target 仍使用原实现。物理后端从真实子步接触传感器判断非轮碰撞，沿用物理倾角阈值和参考时限。二值接触及终止用于门控。连续状态保留 BPTT。

| 环节 | 生产基线 | G1 固定提交对照 | PR 当前提交试验 |
|---|---|---|---|
| MJWarp | 3.16.0，发布包 | `4af093f02a3f48f0009ca7c916674b928136f310` | `123c93fdcb3effc6bd96bb9e9d0749a7c9d28707` |
| MuJoCo | 3.16.0 | 3.16.0 | mujoco-core 4.2.0 |
| Warp | 1.18.0+cu12 | 1.18.0+cu12 | 1.20.0+cu12 |
| PyTorch | 2.11.0+cu126 | 2.11.0+cu126 | 2.11.0+cu126 |
| MJLab | 1.6.0，`8bb2bc9e187797689ec82c78c35019afd2fd0376` | 同基线 | 同基线 |

硬件为 RTX 4070 SUPER 12 GiB，驱动 535.230.02，设备报告 CUDA 12.2。Warp 的 CUDA 12 构建报告工具包 12.9。标准 PyPI 的 Warp 1.20.0 使用 CUDA 13，当前驱动下实测只枚举 CPU。隔离环境安装 NVIDIA GitHub Release 的 `1.20.0+cu12` 后，成功枚举 CUDA GPU。校验的 CUDA 12 wheel SHA-256 为 `85bca209cfc45db06ecbcc0cdb84cd5bf15da3db4a837de5fb78fdbc5be464fa`。[Warp CUDA 12 wheel](https://github.com/NVIDIA/warp/releases/tag/v1.20.0)

G1 对照已包含作者 `357a75d` 后的两项第三方修复，分别纠正金字塔接触活动行检查和执行器限幅伴随。Go2W 使用椭圆摩擦锥，执行器限幅修复仍相关。当前 PR 使用自己的碰撞几何反向传播与执行器限幅分支。两套外部提交分别在隔离环境运行，未叠加本地外部源码补丁。[第三方固定提交与安装说明](https://github.com/saucesaft/differential_policies/tree/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad#mujoCo-warp-backend-optional) · [执行器限幅补丁](https://github.com/rakhimovv/mujoco_warp/commit/4af093f02a3f48f0009ca7c916674b928136f310)

## 隔离环境

从已有的 SuperMimic Python 环境建立隔离 venv，共用原 MJLab 与 PyTorch。正式训练通过进程作用域的 `PYTHONPATH` 使用固定的 MJWarp PR 源码。评测使用原始 Python 环境。

```bash
WORKSPACE=/home/yifeiy/ws_go2_unilab
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
HAD="$WORKSPACE/research/go2w_had"
PIN=123c93fdcb3effc6bd96bb9e9d0749a7c9d28707
WHEEL='warp_lang-1.20.0+cu12-py3-none-manylinux_2_28_x86_64.whl'

mkdir -p "$HAD/pr1535"
"$STOCK" -m venv --system-site-packages "$HAD/modern-venv"
curl -fL "https://codeload.github.com/google-deepmind/mujoco_warp/tar.gz/$PIN" \
  -o "$HAD/mjwarp-pinned.tar.gz"
tar -xzf "$HAD/mjwarp-pinned.tar.gz" --strip-components=1 -C "$HAD/pr1535"
curl -fL "https://github.com/NVIDIA/warp/releases/download/v1.20.0/$WHEEL" -o "$HAD/$WHEEL"
printf '%s  %s\n' 85bca209cfc45db06ecbcc0cdb84cd5bf15da3db4a837de5fb78fdbc5be464fa "$HAD/$WHEEL" \
  | sha256sum -c -
"$HAD/modern-venv/bin/python" -m pip install --no-deps 'mujoco-core==4.2.0' "$HAD/$WHEEL"
PYTHONPATH="$HAD/pr1535" "$HAD/modern-venv/bin/python" -c \
  'import mujoco, mujoco_warp, warp; print(mujoco.__version__, mujoco_warp.__file__); warp.init(); assert warp.is_cuda_available()'
```
