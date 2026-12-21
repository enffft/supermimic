# Go2W V9 Structured Motion Estimation and Error Feedback

V9 introduces a causal proprioceptive motion estimator and a bounded SE(2) feedback state to the MJLab V8 SuperMimic learner. The Actor architecture is **270 → 512 → 256 → 64 → 16**, with ELU hidden layers and Tanh output. The pinned upstream Blind Actor uses 256/128/64. The larger first and second layers are the requested V9 architecture.

The implementation is opt-in through `--motion-estimation-config`. The original V8 source generation, reward configuration, terrain revision and control model are preserved. The initial V9 Actor is random. The estimator can be initialized independently using real rollouts from the original 145k policy.

- [Architecture and temporal contract](architecture.md)
- [Implementation audit](implementation_audit.md)
- [Validation report](validation_report.md)
- [Recorded CPU validation](validation.json)
- [Physical smoke results](smoke_results.json)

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

The following commands are for future training. No formal training was launched during this development task. Use new output directories. The estimator pretraining budget below is an adjustable example.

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

The shipping configuration uses 2048 environments, WM batch 2048, imagination batch 4096, micro-batch 1024, H32, history 5 and a 512-step ring. It explicitly selects eager recurrent imagination, fixed-shape eager WM, and eager Critic/lambda returns. GPU validation must precede a resource-intensive run.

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

The evaluator and exporter were exercised on the CPU smoke checkpoint. The play adapter uses the same stateful policy, including episode and manual resets. Its interactive window was not exercised during this task.

## Current status

CPU mathematical, synthetic sequence, H32, recursive ONNX and real MJLab training-chain tests passed. CUDA validation, compiled recurrent imagination and full-scale memory/throughput remain open. The existing M1 job continued on the GPU. The smoke weights are randomly initialized engineering test artifacts and have no validated locomotion performance.
