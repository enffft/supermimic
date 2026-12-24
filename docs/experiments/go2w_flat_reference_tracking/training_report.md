# Training report

## Engineering validation

The complete V9 chain passed in the `supermimic` runtime environment using the pinned upstream checkout and the existing 431-clip bank.

- Four-environment full-chain short test. 153 WM optimizer steps, 11 Estimator updates, 11 H32 imagination calls, 11 Actor updates, 11 Critic updates, and 11 Target Critic updates. The run saved `model_80.pt` and `model_160.pt`.
- Checkpoint restore. `model_80.pt` loaded successfully and the resumed run completed physical step 81 with the restored V9 network and Estimator states.
- 2,048-environment full-batch short test. 612 WM optimizer steps, 11 Estimator updates, 11 H32 imagination calls, 11 Actor updates, 44 Critic minibatch updates, and 11 Target Critic updates. Fixed-shape compiled WM, compiled Critic loss, compiled lambda returns, FP32, queued execution, 4,096 imagination batch, 1,024 micro-batch, and H32 were all active.

The machine is an RTX 4070 SUPER with CUDA driver 12.2. MuJoCo-Warp reported solver and line-search iteration warnings during the 2,048-environment smoke under random early physical transitions. The run completed without numerical recovery skips. These warnings are recorded as a physical-solver observation and were not hidden by changing reward or quality thresholds.

## Formal run

The formal scratch run was launched with the V9 configuration and a 45,000-iteration budget at

`/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/flat_reference_tracking_v9_formal_run`

The formal run uses 2,048 environments, the existing Motion Bank, pure reference tracking, and no WM or Actor warm start. Its current launch metadata is in `data/formal_launch.json`. Final checkpoint and physical policy evaluation results will be appended after the process reaches a checkpoint.
