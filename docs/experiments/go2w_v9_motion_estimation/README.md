# Go2W V9 Structured Motion Estimation and Error Feedback

The initial wheel-axis slip, pure-omni release and scratch learning schedule are documented in [axial slip and training readiness](axial_slip_and_training_readiness.md), including the two-stage training and independent physical evaluation commands.

The first formal run reached iteration 45000 on 2026-12-22. See [formal training and feedback ablation](formal_training_45000.md) for the paired 84-trial evaluation, estimator errors, 216 feedback-ablation trials and the restored V8 reward gates.

V9 introduces a causal proprioceptive motion estimator and a bounded SE(2) feedback state to the MJLab V8 SuperMimic learner. The Actor architecture is **270 → 512 → 256 → 128 → 16**, with ELU hidden layers and Tanh output. The pinned upstream Blind Actor uses 256/128/64. V9 uses configurable Actor widths.

The implementation is opt-in through `--motion-estimation-config`. The original V8 source generation, reward configuration, terrain revision and control model are preserved. The initial V9 Actor is random. The estimator can be initialized independently using real rollouts from the original 145k policy.

- [Architecture and temporal contract](architecture.md)
- [Implementation audit](implementation_audit.md)
- [Validation report](validation_report.md)
- [Current numerical and physical validation data](optimization_validation.json)
- [Current GPU benchmark and update counts](optimization_benchmark.json)
- [Original CPU validation](validation.json)
- [Original CPU smoke results](smoke_results.json)

## Reproduction

Run from the existing checkout using the existing Python environment.

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
PY="$A/venv/bin/python"
REF=/home/yifeiy/ws_go2_unilab/go2w-supermimic-reference
T=tools/go2w_reference
LEGACY="$A/training/omni_precision_joint_20261216_seed0/model_46900.pt"
common=(--reference "$REF" --aligned --execution queued
  --optimization-config "$T/precision_optimization_config.json"
  --motion-estimation-config "$T/motion_estimation_config.json"
  --config "$T/v9_training_config.json" --profile-every 0)
```

The following commands reproduce the training setup. Use new output directories. The estimator pretraining budget below is an adjustable example.

### 1. Pretrain the motion estimator using the frozen 145k Actor

```bash
OUT="$A/training/v9_estimator_pretrain"
"$PY" "$T/train.py" "${common[@]}" --profile "$OUT/profile.json" -- \
  --estimator-pretrain-only --no-actor-observe-wheel-velocity \
  --init-actor "$LEGACY" --iterations 1000 --save-interval 500 --output "$OUT"
```

The Actor remains 245D with its original normalizer. The extra measured wheel observations are recorded by the estimator sidecar. The original checkpoint SHA256 is `5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5`.

### 2. Fresh V9 joint training

```bash
OUT="$A/training/v9_fresh"
"$PY" "$T/train.py" "${common[@]}" --profile "$OUT/profile.json" -- \
  --output "$OUT"
```

To initialize the estimator from the previous pretraining example, append `--init-estimator "$A/training/v9_estimator_pretrain/model_1000.pt"` after the separator. An optional `--init-world-model PATH` loads compatible World Model parameters with a fresh optimizer. A full V9 resume uses `--resume PATH` with matching architecture/configuration and a new output directory. The new simulator starts with clean recurrent states and Replay.

The shipping configuration uses 2048 environments, WM batch 2048, imagination batch 4096, micro-batch 1024, H32, history 5 and a 512-step ring. It enables compiled recurrent imagination, fixed-shape compiled WM, compiled Critic and lambda returns, and a compiled estimator step. The 2048-environment engineering pressure test passed with the full effective batch and horizon.

### 3. Evaluate, visualize and export a V9 checkpoint

Set `CKPT` to a V9 checkpoint. The native CPU evaluator automatically selects the recursive policy from its metadata. Evaluation uses real physics.

```bash
CKPT="$A/training/v9_fresh/model_5000.pt"
"$PY" "$T/evaluate.py" --reference "$REF" --aligned \
  --optimization-config "$T/precision_optimization_config.json" \
  --native --device cpu --checkpoint "$CKPT" \
  --output "$A/v9_eval_5000" --seeds 2026
"$PY" "$T/play.py" --reference "$REF" --checkpoint "$CKPT" \
  --device cpu --terrain-kind flat --terrain-level 0 --vx 0.3 --vy 0.0 --wz 0.0
"$PY" "$T/actor_checkpoint.py" export --reference "$REF" \
  --checkpoint "$CKPT" --output "$A/v9_actor_5000.onnx"
```

The evaluator (clean and noisy) and exporter were exercised on the GPU pressure-test checkpoint. The play adapter uses the same stateful policy, including episode and manual resets. Its interactive window was not exercised during this task.

## Current status

The GPU training chain and compiled numerical checks passed, including the 2048-environment pressure test. Replay anchors are enabled by default. The formal run restored the V8 rolling and posture penalty formulas at iteration 25600 via the adaptive penalty switch, which now defaults to disabled. Axial slip remains enabled on flat ground. Evaluation supports clean observations and `--training-wheel-noise` for a wheel-sensor robustness test.

- [Acceleration benchmark](acceleration_benchmark.md)
- [Adaptive reward design](adaptive_reward_design.md)
- [Reusable training acceleration guide](../../engineering/go2w_training_acceleration.md)

The formal checkpoint has completed independent physical tracking, terrain and feedback-ablation evaluations. The remaining performance limitations and the measured contributions of the estimator are detailed in the formal training report.
