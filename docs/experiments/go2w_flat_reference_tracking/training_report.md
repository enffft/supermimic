# Training report

## Initial V9 integration validation

The complete V9 chain passed in the `supermimic` runtime environment using the pinned upstream checkout and the existing 431-clip bank.

- Four-environment full-chain short test. 153 WM optimizer steps, 11 Estimator updates, 11 H32 imagination calls, 11 Actor updates, 11 Critic updates, and 11 Target Critic updates. The run saved `model_80.pt` and `model_160.pt`.
- Checkpoint restore. `model_80.pt` loaded successfully and the resumed run completed physical step 81 with the restored V9 network and Estimator states.
- 2,048-environment full-batch short test. 612 WM optimizer steps, 11 Estimator updates, 11 H32 imagination calls, 11 Actor updates, 44 Critic minibatch updates, and 11 Target Critic updates. Fixed-shape compiled WM, compiled Critic loss, compiled lambda returns, FP32, queued execution, 4,096 imagination batch, 1,024 micro-batch, and H32 were all active.

The machine is an RTX 4070 SUPER with CUDA driver 12.2. MuJoCo-Warp reported solver and line-search iteration warnings during the 2,048-environment smoke under random early physical transitions. The run completed without numerical recovery skips. These warnings are recorded as a physical-solver observation and were not hidden by changing reward or quality thresholds.

## Reward correction and validation

The original formal run completed 45,000 iterations on December 25. It used world-frame reference velocities and wheel centers, mismatched SE(2) origins in imagination, applied a sigmoid to measured contact flags and started RSI at frame zero. The original formal output directory, including its logs and checkpoint files, was deleted at the user's request.

The corrected revision passed three regression tests covering a fully matching state, invariance to global XY translation and yaw rotation, and zero pose error across H32 starting from an interior frame and crossing ±π. The maximum absolute difference between transformed bank wheel centers and V9 forward kinematics was 3.58 × 10⁻⁷ m across 142,731 reference frames.

The GPU test used 12 environments, 32 H32 seeds per update and micro-batches of 16. It completed 12 World Model updates, three Estimator and Actor updates each, 60 Critic minibatch updates and three Target Critic updates. The Actor gradient norm was 0.15745. The test saved `model_3.pt`. See the [validation summary](data/reference_reward_fix_validation.json).

Run the three regression tests from the repository root.

```bash
python tools/go2w_reference/test_reference_tracking.py --reference ../go2w-supermimic-reference -v
```

Reproduce the GPU check with the formal launcher command in the [README](README.md), using `tools/go2w_reference/precision_optimization_config.json` for the optimization configuration, a fresh output path and the following overrides after `--`.

```bash
--num-envs 12 --iterations 3 --replay-prefill-steps 149 --warmup 0 \
--wm-batch 32 --wm-micro-batch 32 --imag-batch 32 --imag-micro-batch 16 \
--log-interval 1 --output /path/to/new/smoke
```

The corrected run was stopped at the user’s request. The latest run state is recorded in the [launch record](data/formal_launch.json).
