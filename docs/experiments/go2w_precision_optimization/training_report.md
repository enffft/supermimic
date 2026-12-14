# V8 后训练验证报告

## 实际训练

从只读 V7 model_60000.pt 开始，按 Revision 8 配置执行 1000 轮，输出 Revision 8 model_61000.pt。Replay 重新采集；Actor 预热 300 轮。训练规模及算法配置：

- 2048 环境；Actor effective batch 4096，micro batch 1024，H32；
- WM batch 2048、micro batch 2048，每轮 4 次更新；
- Critic 5 epochs × 4 minibatches；
- queued、FP32、compile-learning all；
- 实际更新：WM 3972、Actor 700、Critic 14000；跳过更新 0，异常环境恢复 0。
- 训练期间记录到 311 次 fall termination 事件及末轮累计 308 次非轮接触终止计数。它们是 episode 终止事件计数，不是 unique robot 数或独立失败率。

checkpoint 位于本机：
 /home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/precision_post_training_fix_20261214-1848_seed0/model_61000.pt

SHA-256：ab1c03d3e9634625d7f361c17187de1b9c4687e36e45c7b7a954a6fe3919e416。权重和完整高频遥测留在本机，未加入 Git。完整逐项结果见 data/post_training_validation.json。

## 性能和资源

稳态 697 个 iteration 样本的中位每轮 524.71 ms：3903.1 真实 transitions/s、249797.7 imagined transitions/s、1.902 iteration/s。首轮策略编译开销约 58.98 s；测得首个物理步后至运行结束 522.39 s。对照同机既有基线 4251.1 transitions/s，短测下降约 8.2%；本次目标是正确性验证，不应宣传性能提升。驱动报告 CUDA 12.2，故 MJWarp CUDA Graph 未启用。

资源峰值：Torch allocated 3325 MiB、reserved 3396 MiB；主机侧整卡 GPU 使用峰值约 7100 MiB；Warp pool high-water 2791 MiB；进程非 Torch GPU 约 3060 MiB；进程 RSS 3017 MiB。稳态 GPU 利用率均值 77.6%，进程 CPU 均值 97.6%。

## 采样与训练信号

1000 轮共 2,048,000 个环境步。采集到低速纵向/侧移/偏航命令分别 587011/216701/154936 次，占全部 env-step 的 28.66%/10.58%/7.57%；三个轴正负样本计数接近，零命令平均比例 11.18%。700 次 Actor imagination 起始命令中的低速比例分别为 28.46%/10.44%/7.58%。

首个 Actor 更新前，WM loss 从 step 60050 的 0.0775 逐步升至 step 60300 的 0.2181；step 61000 WM/Actor/Critic loss 分别为 0.3031/-9.4609/0.007894。Replay 是重新采集的，不能将这组数值与 V7 不同分布的历史 loss 当作严格配对因果比较。

## GPU 环境和 checkpoint 验收

训练按正式尺寸完成且更新计数正常，未出现 CUDA/Warp 错误、非有限更新或无效环境恢复。V7→V8迁移和 V8→V8 checkpoint 恢复均在 CUDA 上通过；奖励对拍和课程生成器证据见 reward_validation.md。

这一短训证明完整训练链路可运行到 61000，不能代替 20000 轮长期稳定性或能力证明。平地/楼梯关键评测见 evaluation_report.md。

## 尚未启动的正式续训命令

以下命令从已验证的 61000 checkpoint 继续至全局 80000（剩余 19000 轮；加上本次 1000 轮，对应总计新增 20000 轮）。本次没有执行它。

    set -euo pipefail
    base=/home/yifeiy/ws_go2_unilab
    ref="$base/go2w-supermimic-reference"
    artifact="$base/artifacts/go2w_reference_reproduction"
    py="$artifact/venv/bin/python"
    cfg=tools/go2w_reference/precision_post_training_config.json
    opt=tools/go2w_reference/precision_optimization_config.json

    export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export MUJOCO_GL=egl WARP_CACHE_PATH="$artifact/cache/warp"
    export TORCHINDUCTOR_CACHE_DIR="$artifact/cache/inductor" TORCHINDUCTOR_COMPILE_THREADS=1
    unset CUDA_LAUNCH_BLOCKING
    mkdir -p "$artifact/training"
    run="$artifact/training/precision_optimization_$(date +%Y%m%d-%H%M%S)_seed0"

    "$py" -u -B tools/go2w_reference/train.py \
      --aligned --reference "$ref" --config "$cfg" \
      --optimization-config "$opt" --profile "$run.profile.json" \
      --profile-every 0 --execution queued --compile-learning all --precision fp32 -- \
      --resume "$artifact/training/precision_post_training_fix_20261214-1848_seed0/model_61000.pt" \
      --output "$run" --num-envs 2048 --iterations 80000 \
      --imag-batch 4096 --imag-micro-batch 1024 --wm-batch 2048 \
      --wm-micro-batch 2048 --horizon 32 --save-interval 1000 \
      --log-interval 50 --seed 0 2>&1 | tee "$run.log"
