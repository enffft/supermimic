# 后训练状态

**没有启动训练。** 用户要求先修改并推送代码，暂不自行开始完整后训练。本报告不包含新策略的收敛、吞吐量、显存或稳定性结果。

已准备的训练配置从 `model_60000.pt` warm start，目标 global step `80000`（新增 20000 轮），Replay 重新收集并 warmup 300 轮。新增检查点每 1000 轮保存，因此首次新增检查点为 step 61000。Actor 与 WM 权重继承；WM optimizer/normalizer 继承并以 `1e-4` 更新；Actor optimizer 继承后由 step 60000 起以 `3e-5` 峰值规模预热；Critic 扩展 3 个输入维度并重新初始化 optimizer；Replay 不恢复。

## 后续启动命令

在仓库根目录确认 GPU 空闲后执行。该命令只写入全新输出目录，保留原始 V7 训练目录和模型。

```bash
set -euo pipefail
base=/home/yifeiy/ws_go2_unilab
ref="$base/go2w-supermimic-reference"
artifact="$base/artifacts/go2w_reference_reproduction"
py="$artifact/venv/bin/python"
cfg=tools/go2w_reference/precision_post_training_config.json
opt=tools/go2w_reference/precision_optimization_config.json

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MUJOCO_GL=egl
export WARP_CACHE_PATH="$artifact/cache/warp"
export TORCHINDUCTOR_CACHE_DIR="$artifact/cache/inductor"
export TORCHINDUCTOR_COMPILE_THREADS=1
unset CUDA_LAUNCH_BLOCKING

mkdir -p "$artifact/training"
run="$artifact/training/precision_optimization_$(date +%Y%m%d-%H%M%S)_seed0"
profile="$run.profile.json"
checkpoint="$artifact/training/blind_locomotion_20261214-020000_seed0/model_60000.pt"

"$py" -u -B tools/go2w_reference/train.py \
    --aligned \
    --reference "$ref" \
    --config "$cfg" \
    --optimization-config "$opt" \
    --profile "$profile" \
    --profile-every 0 \
    --execution queued \
    --compile-learning all \
    --precision fp32 \
    -- \
    --resume "$checkpoint" \
    --output "$run" \
    2>&1 | tee "$run.log"
```

这个命令尚未运行。启动前仍需完成 GPU 物理/奖励对拍和上述待验收项目；尤其不能把 CPU 公式通过当作正式长训批准或安全证明。
