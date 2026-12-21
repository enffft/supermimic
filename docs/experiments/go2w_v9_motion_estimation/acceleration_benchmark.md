# V9 GPU acceleration benchmark

RTX 4070 SUPER 12 GiB, driver 535.230.02, existing MJLab/Warp/PyTorch environment, FP32 and queued execution. GPU was free of other compute processes at the beginning. All runs were bounded engineering tests, with eight effective Actor updates and 150 real control steps per environment collected before the first update, followed by seven ordinary training iterations.

The matched 2048-environment tests use seed 0, Replay length 512, WM H8 / batch 2048 / four updates, Actor H32 / batch 4096 / micro-batch 1024, and 20 Critic optimizer steps per iteration. V9 uses estimator burn-in 50, supervised sequence 100, batch 128. The V8 and original V9 variants were materialized at commit b866a6c and instrumented with the same initial collection burst. The Actor widths, observation schemas and reward variants differ as intended. The interval estimates use iterations 4–8, excluding initial fill and compilation. Stage timing includes profiling synchronization.

## Results

| Method | Real transitions/s | Actor updates/s | WM updates/s | Estimator updates/s | Sampled whole-GPU peak (MiB) |
|---|---:|---:|---:|---:|---:|
| V8 accelerated (245D) | 3173.8 | 1.550 | 6.199 | — | 6952 |
| V9 original eager (270D) | 402.7 | 0.197 | 0.786 | 0.197 | 6051 |
| V9 optimized (270D) | 2466.4 | 1.204 | 4.817 | 1.204 | 7258 |

The optimized V9 achieved 6.12× the historical V9 eager throughput and 77.7% of V8 throughput in this short benchmark.

| V9 scale | Transitions/s | Actor updates/s | WM updates | Estimator updates | Actor updates | Critic updates | Rejected | Peak sampled GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 92.6 | 1.447 | 32 | 8 | 8 | 160 | 0 | 3104 |
| 512 | 744.9 | 1.455 | 32 | 8 | 8 | 160 | 0 | 3929 |
| 1024 | 1383.2 | 1.351 | 32 | 8 | 8 | 160 | 0 | 4528 |
| 2048 | 2466.4 | 1.204 | 32 | 8 | 8 | 160 | 0 | 7258 |

All scales ran the full effective learning batch. The 2048 run collected 321536 real transitions. The ring was allocated at its full 512-row capacity. It reached 157 populated rows, sufficient for the 150-frame estimator window. Peak allocated Torch memory was 4241.5 MiB and the V9 sidecar allocation was 557 MiB, including 296 MiB of recurrent anchors and 8 MiB of version stamps.

| Stage (median ms in stable window) | V8 | Original V9 | Optimized V9 |
|---|---:|---:|---:|
| Physics | 235.05 | 232.31 | 234.62 |
| One WM optimizer update | 15.15 | 82.24 | 14.60 |
| Actor H32 forward/backward and update | 269.49 | 2535.89 | 362.72 |
| Estimator update | — | — | 86.26 |
| Estimator seed | — | — | 12.02 |
| Actor/Critic combined policy update | 325.46 | 2609.98 | 414.90 |

The original benchmark wrapper did not separately instrument estimator and seed timing. The 32-env first compiled smoke took 86.68 s including initial compilation, compared with 9.49 s for eager. At full learning batch, 64-env first compilation and run took 153.44 s. Cached 512/1024/2048 runs took 28.46/35.47/49.63 s. Compiler timing breakdown, GPU utilization samples and exact stage traces are in the local profiles and the summarized JSON. Physics CUDA Graph capture was disabled by the existing driver/runtime. Full-graph fixed-shape kernels stayed enabled.

## Reproduction

Use [the engineering guide](../../engineering/go2w_training_acceleration.md) for environment and commands. Run `benchmark_v9.py` with variants v8, v9_original and v9_optimized, keeping the output directories distinct. The additional v9_eager option is available for controlled comparisons of the new math with eager execution.

Raw profiles, configurations, checkpoints and logs are under `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/v9_optimization_ym3iFM/`. These short benchmarks establish execution and resource feasibility. Long-run throughput and learned policy quality remain to be measured.
