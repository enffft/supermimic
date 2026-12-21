# V9 validation report

All validation was performed on CPU in the existing Go2W Python environment. An M1 training process occupied the GPU during the experiment. CPU tests used single-thread BLAS and low process priority. The full-scale V9 training configuration was prepared for future use.

## Mathematical and network verification

| Check | Result |
|---|---|
| Zero and perfect tracking | Pass |
| Constant 0.02 m/s velocity deficit, tau=3 s | 0.0601974 m after 30 s, consistent with the discrete decay formula |
| Euclidean translation and wrapped yaw limits | Pass |
| Pure rotation of previous error and mixed SE(2) composition | Pass |
| SE(2) exp/log/inverse and finite zero-angle gradient | Pass |
| Tilted-frame horizontal velocity and yaw rate | Pass |
| Zero residual equals midpoint integration | Pass |
| Immediate stop, GRU continuation, restart and isolated reset | Pass |
| Previous-command time alignment | Pass |
| Term-major history extraction and Actor input shape | Pass |
| Sagittal mirror round-trip and eligible symmetry gradient | Pass |
| Privileged velocity/height perturbation | Pass |
| Replay ring wrap and episode-aware burn-in | Pass |

Synthetic sequence fitting reduced normalized total loss from 0.22661 to 0.00202 in 25 updates. GRU, velocity and residual head gradients were finite and nonzero. The H32 synthetic model test produced a nonzero action-to-estimator gradient norm of 0.04869 and matching full-batch/micro-batch gradients with identical noise. During Actor/Critic optimization every estimator parameter remained exactly equal to its saved value.

## Real MJLab physical training smoke

The formal wrapper materialized the actual pinned V8+V9 source and launched the terrain revision 8 environment on CPU using MuJoCo Warp CPU kernels. Each run used 16 environments, 20 ms control, FP32, WM window 8, WM batch 4/micro-batch 2, imagination batch 4/micro-batch 2, H32, one Critic epoch and minibatch. For a short test the estimator used burn-in 3, supervised length 5 and batch 4.

| Run | Physical control steps per env | WM updates | Estimator updates | Actor updates | Critic updates | Rejected updates |
|---|---:|---:|---:|---:|---:|---:|
| Fresh V9 | 9 | 2 | 2 | 2 | 2 | 0 |
| V9 resume | 9 additional | 2 additional | 2 additional | 2 additional | 2 additional | 0 |
| Frozen 145k estimator pretraining | 9 | 0 | 2 | 0 | 0 | 0 |

Final fresh-run losses were WM 85.2163, Actor 1.21981 and Critic 0.95707. Actor gradient L2 was 0.85310. The four estimator losses were 0.145782, 0.104663, 0.007952 and 4.91e-7 after the second update. These values establish execution and numerical finiteness. The extremely short run does not establish learning quality.

Resume restored all model/optimizer counters and the estimator optimizer, rebuilt Replay, and completed two further updates. The separate 145k pretraining smoke verified exact equality of every resulting legacy Actor parameter and RunningNorm tensor against the original 145k checkpoint. Only its estimator optimizer advanced.

## Inference and compatibility

Two independently loaded recursive PyTorch policies returned identical actions over eight frames including partial reset. The checkpoint export tested 12 recurrent ONNX Runtime steps with changing commands and reset masks. Maximum absolute action mismatch was 2.98e-8. The native MuJoCo CPU evaluation completed the forward +0.10 m/s case entry and produced CSV/JSON/telemetry. The randomly initialized smoke policy terminated after 1.04 s and failed the task.

The V8 opt-off source generation comparison passed across 74 files. The interactive play window was not opened. The GPU, CUDA stream behavior, compiled recurrent imagination, default 2048-environment throughput and peak device memory remain unverified.

## Reproduce the engineering smoke

Use the environment variables and common arguments from [README](README.md). Create a new local directory and a shortened motion configuration.

```bash
DEV=$(mktemp -d "$A/v9_smoke_XXXXXX")
"$PY" - "$T/motion_estimation_config.json" "$DEV/motion.json" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
cfg.update(burn_in=3, sequence_length=5, batch=4)
Path(sys.argv[2]).write_text(json.dumps(cfg))
PY
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
small=(--device cpu --num-envs 16 --iterations 9 --buffer-len 16
  --wm-batch 4 --wm-micro-batch 2 --wm-updates 1
  --imag-batch 4 --imag-micro-batch 2 --warmup 7
  --critic-epochs 1 --critic-minibatches 1 --archive-size 16
  --save-interval 9 --log-interval 1)
nice -n 15 "$PY" "$T/train.py" "${common[@]}" \
  --motion-estimation-config "$DEV/motion.json" --profile "$DEV/profile.json" -- \
  "${small[@]}" --output "$DEV/fresh"
"$PY" "$T/validate_motion_estimation.py" --reference "$REF" \
  --checkpoint "$DEV/fresh/model_9.pt" --output "$DEV/validation.json"
```

For resume add `--iterations 18 --resume "$DEV/fresh/model_9.pt"` and change output/profile to new paths. For the independent pretraining run add `--estimator-pretrain-only --no-actor-observe-wheel-velocity --init-actor "$LEGACY"` to the small configuration and use new paths. The validator accepts `--pretrain` and `--original` to check Actor equality. The exporter and evaluator commands in README can use the resulting smoke checkpoint.

## Local evidence

The full original smoke logs, profiles, checkpoint files, ORT model and physical telemetry are retained under

```text
/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/v9_development_QEzMgC/
```

The CPU chain is ready for further controlled smoke testing. Formal V9 training remains pending the GPU availability and a CUDA smoke run.
