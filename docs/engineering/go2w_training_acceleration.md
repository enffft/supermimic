# Go2W training acceleration

This guide consolidates the verified MJLab V8 and V9 execution paths. Source generation is pinned at upstream `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`. V9 uses the original V8 physics and 50 Hz control. See the prior [stream and acceleration investigation](../experiments/go2w_reference_reproduction/acceleration_debugging.md) and [V9 benchmark](../experiments/go2w_v9_motion_estimation/acceleration_benchmark.md).

## Default execution

| Component | Default | Validation and limits |
|---|---|---|
| Physics | Queued, FP32 | Torch and Warp run on the same explicit blocking stream. The current driver reports CUDA 12.2 and MJLab physics CUDA Graph capture is disabled. |
| WM | fixed_shape_compiled | Full-graph single-step compilation with H8 autoregression. Masks preserve the valid prefix and first collision targets. Use safe finite sentinels for invalid rows. |
| Actor | compiled imagination | Compile one recurrent physical/reward/estimator step and reuse it over H32. Freeze WM, target Critic and estimator weights during Actor optimization. |
| Critic | compiled minibatch loss | Preserves TD(lambda) targets and the existing Adam update count. |
| Lambda returns | compiled | Fixed H32 target calculation. |
| Estimator | compiled FP32 step | Reuse the compiled GRU/SE(2) step across burn-in and supervised recurrence. Vectorize time-domain loss reductions. |
| Replay | GPU ring and separate WM event archives | Read the actual fields needed by each consumer. Keep the pre-frame anchor, label, episode and version sidecar outside WM archives. |
| Gradients | 4096/1024 micro-batching | Four H32 micro-batches per Actor update, scaled by each micro-batch fraction. Apply symmetry with the global eligible-sample denominator. |
| Logs | Scalar/tensor buffering | Convert estimator metrics at log boundaries. Diagnose each loss gradient at interval 100. Preserve finite-loss and finite-gradient enforcement. |

The current default lives in `tools/go2w_reference/v9_training_config.json` and `motion_estimation_config.json`. Module-level eager overrides remain available for equivalence and fault diagnosis. Compilation errors raise instead of silently bypassing the selected path.

## Reproduction

Use the existing Go2W venv and repository. Inspect GPU occupation before beginning.

```bash
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
PY="$A/venv/bin/python"
REF=/home/yifeiy/ws_go2_unilab/go2w-supermimic-reference
T=tools/go2w_reference
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
nvidia-smi
"$PY" "$T/benchmark_v9.py" --reference "$REF" --num-envs 2048 \
  --variant v9_optimized --output "$A/benchmark_v9_new"
```

The benchmark collects 150 physical rows before its first update, then runs seven ordinary iterations with one control step per environment. The effective Actor batch, H32, WM batches, Critic epochs, and estimator sequence length use production settings. Measure the last five update intervals from metrics.jsonl to exclude initial collection and compile. The historical variants `v8` and `v9_original` archive the pinned earlier commit and add only the benchmark prefill option, retaining the historical training math. Use distinct output paths. The `v9_eager` variant runs the current mathematical design with eager learning kernels.

## Recurring performance pitfalls

- Keep Torch/Warp tensor views and action writes in the shared ordered scope. An earlier V8 acceleration attempt read stale physics because two streams were active.
- Compile fixed-size step kernels. Outer H8/H32 loops and fixed estimator lengths preserve manageable compile graphs and gradients. Keep tensor shapes, strides and parameter freeze state consistent.
- Retain global normalization of valid WM windows, collision labels and symmetry samples when accumulating gradients. A micro-batch size reduction preserves the effective optimization batch.
- Keep the recurrent anchor detached before H32 and supervised sequences. The H32 recurrence itself stays differentiable. Do not inject GT state into the seed.
- Use time-major contiguous estimator frames and batched label loss reductions. Profile anchor gathering, estimator update and imagination separately.
- Avoid per-step CPU copies of metric tensors. Finite checks intentionally synchronize as needed. Profiling with synchronization has a different cost from normal training, so state the profiling mode.
- Report cold compilation, warm steady-window throughput, actual update counts, rejection counts, and peak Torch and whole-device storage. Run a real populated-Replay smoke at the final scale.

Long-duration allocator behavior, repeated compilation after unusual checkpoint changes and performance with future recurrent modules remain to be measured. The current short GPU runs support the default engineering configuration.
