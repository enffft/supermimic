# V9 formal training and motion feedback evaluation (2026-12-22)

The first formal V9 run reached global iteration 45000 and 44100 successful Actor updates. The Actor was initialized randomly, with the 145k World Model and independently selected Stage 1 estimator from [warm-start initialization](warmstart_initialization.md). The final continuation started at 03:00 and finished at 07:38 CST on December 22. The checkpoint manifest verifies the final SHA256 `0571052494df7d9187d8229b20efe7fd55257523034f2ae9ddd82bdbcb1509cc`.

## Training and reward correction

After the 25600 checkpoint, `adaptive_leg_motion.enabled` was set to false to restore V8 `rolling_gate`, `rolling_costs` and `posture_cost` formulas. At a local height range of at least 6 cm, V8 releases both rolling-leg and unnecessary-lift penalties completely. The previous V9 adaptive lower bound was 0.2, including near steps. V8 hip and thigh/calf posture scales also replace the adaptive scales. Flat-only axial slip remains enabled at weight −0.05. The estimator compatibility check permits changes to this reward-only configuration while requiring matching remaining estimator settings. The 32-environment compiled resume test completed three further updates of all four learners with zero skipped updates. The 45000 run restored the original optimizer and schedule states, retained 300 Replay refill steps, and used the full 2048 environments, imagination 4096/micro 1024/H32, FP32 queued compiled paths.

| Global iteration | Actor updates | Mean terrain level | Up stair environments at ≥12 cm | Up stair environments at 16 cm |
|---:|---:|---:|---:|---:|
| 25600 | 25000 | 1.436 | 136 | 14 |
| 30900 | 30000 | 1.618 | 181 | 31 |
| 35900 | 35000 | 1.729 | 199 | 34 |
| 40900 | 40000 | 1.811 | 205 | 41 |
| 45000 | 44100 | 1.867 | 220 | 41 |

At completion there were 179916 WM updates, 882000 Critic updates and 44553 estimator updates, with zero skipped updates. Actor LR reached 1.2e-5. The final continuation completed 19400 environment iterations in 16680 s (approximately 2382 transitions/s including Replay refill and startup). Training curriculum counts measure population and progress under training commands. The independent physical evaluation below uses fixed commands.

![Training milestone curves](data/formal_training/training_milestones.png)

## Paired physical evaluation

Native MuJoCo using the compiled MJLab scene, CPU, shared flat initialization, no extra wheel observation noise, seeds 2026/2027/2028. Each checkpoint completed 28 selected cases × 3 seeds = 84 trials. Flat cases run for 10 s and terrain cases for up to 16 s. Terrain traversal uses a +0.50 m/s longitudinal command. The reported RMSE is the mean per-trial steady-state target-axis RMSE across pure-axis flat cases, with forward/backward pooled for vx.

| Metric | V8 145k | V9 25600 | V9 45000 |
|---|---:|---:|---:|
| vx RMSE (m/s) | 0.01660 | 0.00765 | 0.00971 |
| vy RMSE (m/s) | 0.05270 | 0.05623 | 0.07161 |
| wz RMSE (rad/s) | 0.07106 | 0.06365 | 0.07367 |
| Flat pass | 34/57 | 43/57 | 36/57 |
| Terrain pass | 27/27 | 14/27 | 18/27 |
| Total pass | 61/84 | 57/84 | 54/84 |
| Fall | 0 | 0 | 0 |
| Nonwheel collision termination | 0 | 5 | 8 |
| Upstairs 8 cm | 3/3 | 0/3 | 3/3 |
| Upstairs 12 cm | 3/3 | 0/3 | 0/3 |
| Upstairs 16 cm | 3/3 | 0/3 | 0/3 |
| Upstairs 20 cm | 3/3 | 0/3 | 0/3 |
| Downstairs 12 and 20 cm | 6/6 | 6/6 | 6/6 |
| Platform 12 cm | 3/3 | 2/3 | 3/3 |
| Slope 15° and rubble 12 cm | 6/6 | 6/6 | 6/6 |
| Lateral ±0.05 m/s | 4/6 | 6/6 | 0/6 |
| Yaw ±0.10 rad/s | 0/6 | 6/6 | 6/6 |

The 8 cm upstairs and platform cases improved over iteration 25600 after the reward correction and further learning. Higher upstairs cases remain difficult. In the 45000 checkpoint the 12 cm course has only 1.599 m mean progress compared with 2.839 m in V8. Flat tracking worsened during the continuation, especially lateral tracking. Because the reward change and additional updates occurred together, their separate contributions require controlled training comparisons.

## Motion estimator accuracy

The frozen final V9 policy was instrumented at its actual control-time observation. Heading-aligned truth comes from world linear velocity rotated into the heading frame. Completed increments come from consecutive real SE(2) poses. The GT accumulated-error label uses the same decay, clipping and reset rules as deployment, with the previous interval's command. The estimator receives only its original blind history and recurrent state. Accuracy statistics below exclude the first second of each trial. The 18-case, three-seed feedback suite includes 54 full-policy trials, with 24056 valid post-discard control samples. The full-policy trial records match exactly the overlapping 84-trial evaluation cases.

| Group | Samples | Velocity RMSE vx / vy (m/s) | Accumulated error RMSE ex / ey (m) | Yaw error RMSE (rad) |
|---|---:|---:|---:|---:|
| All | 24056 | .04417 / .03077 | .03700 / .01699 | .00750 |
| Flat | 20250 | .03889 / .03095 | .03910 / .01809 | .00736 |
| Terrain | 3806 | .06549 / .02976 | .02276 / .00909 | .00820 |
| Upstairs | 2323 | .08282 / .03766 | .02381 / .00742 | .00926 |
| Actual horizontal speed 0.01–0.05 m/s | 7863 | .02558 / .01640 | .03443 / .01344 | .00816 |

The estimated longitudinal speed has a positive bias of 0.01348 m/s overall. For command vx=0.02 m/s, the average true velocity is 0.0118 m/s and the average estimate is 0.0274 m/s. The true accumulated longitudinal error averages +0.0174 m, while the estimator reports −0.0187 m. For negative 0.02 m/s lateral command, actual vy averages −0.0022 m/s, estimated vy −0.0124 m/s, and true/estimated ey average −0.0388/−0.0204 m. These mismatches can weaken or reverse the corrective feedback. Every sampled full-stop error (2994 samples) and every stop-to-motion restart error (6 samples) is exactly zero.

### Residual Head

The pure-integral comparison uses the same estimated velocity and gyro, the same physical samples and a parallel error recursion with the correction removed. Pose increment RMSE uses the local translation/yaw components.

| Quantity | Pure integral | With Residual Head |
|---|---:|---:|
| Δx RMSE (mm) | .882 | .887 |
| Δy RMSE (mm) | .619 | .619 |
| Δyaw RMSE (mrad) | .288 | .411 |
| ex RMSE (mm) | 36.35 | 37.00 |
| ey RMSE (mm) | 17.64 | 16.99 |
| eyaw RMSE (mrad) | 1.58 | 7.50 |

The residual is not saturated in these samples. The observed aggregate position benefit is limited and the yaw correction increases error. This comparison is on the full policy's trajectories. The effect of a separately trained Actor without the Residual Head remains unmeasured.

## Feedback ablations

All variants use identical frozen 45000 weights, seed and command protocol. The recurrent estimator remains active in every variant. The evaluation masks the specified features immediately before the Actor MLP. These 216 physical rollouts measure dependence on the learned feedback at inference time. Since masking can shift the Actor's input distribution, a training-time architectural advantage would require matched retraining experiments.

| Case | Full | Zero estimated velocity | Zero estimated error | Zero both |
|---|---:|---:|---:|---:|
| All | 36/54 | 33/54 | 29/54 | 19/54 |
| Flat | 30/45 | 31/45 | 23/45 | 18/45 |
| Terrain | 6/9 | 2/9 | 6/9 | 1/9 |
| Upstairs 8 cm | 3/3 | 0/3 | 3/3 | 0/3 |
| Upstairs 12 cm | 0/3 | 0/3 | 0/3 | 0/3 |
| Lateral +0.02 m/s | 3/3 | 2/3 | 0/3 | 0/3 |
| Lateral −0.02 m/s | 0/3 | 0/3 | 0/3 | 0/3 |
| Yaw +0.05 rad/s | 3/3 | 3/3 | 0/3 | 0/3 |
| Yaw −0.10 rad/s | 3/3 | 3/3 | 0/3 | 0/3 |

| Target yaw (rad/s) | Full steady yaw | Zero error steady yaw |
|---|---:|---:|
| +0.05 | +.032 | +.002 |
| +0.10 | +.090 | +.048 |
| −0.10 | −.088 | −.019 |

Estimated velocity feedback contributes to 8 cm ascent and helps control speed on the slope. Cumulative feedback contributes particularly to low-rate yaw and positive low-speed lateral motion. Negative very-low-speed lateral tracking, 12–20 cm ascent and estimator longitudinal bias remain unresolved. This explains why a policy can rely materially on the new feedback while aggregate tracking performance still lags V8 in several cases.

## Artifacts and reproduction

- [Summary including estimator statistics, each case and training milestones](data/formal_training/summary.json)
- [V8 145k trials](data/formal_training/v8_145k.json), [V9 25600 trials](data/formal_training/v9_25600.json), [V9 45000 trials](data/formal_training/v9_45000.json)
- [Full feedback](data/formal_training/feedback_full.json), [zero velocity](data/formal_training/feedback_zero_velocity.json), [zero error](data/formal_training/feedback_zero_error.json), [zero both](data/formal_training/feedback_zero_both.json)
- [Final run configuration and source fingerprints](data/formal_training/resolved_config.json), [checkpoint manifest](data/formal_training/checkpoint_manifest.json), [reward gate regression results](data/formal_training/restored_reward_validation.json)

The final run, weights and full training logs are stored locally under `$A/training/v9_resume_scheduled_20261222-030000_0mvdeE/`, the 25600 baseline comparison under `$A/eval/v9_25600_comparison_EE9LIRWt/`, and final physical rollouts and estimator sample arrays under `$A/eval/v9_45000_comparison_Ka28LjK2/`. The final run source snapshot is preserved under its `source/` directory with the recorded patch hashes.

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
PY="$A/venv/bin/python"
REF=/home/yifeiy/ws_go2_unilab/go2w-supermimic-reference
T=tools/go2w_reference
CKPT="$A/training/v9_resume_scheduled_20261222-030000_0mvdeE/train/model_45000.pt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
E=$(mktemp -d "$A/eval/v9_45000_repeat_XXXXXXXX")
"$PY" "$T/evaluate.py" --reference "$REF" --aligned \
  --optimization-config "$T/precision_optimization_config.json" \
  --native --device cpu --checkpoint "$CKPT" --output "$E/v9" \
  --seeds 2026 2027 2028 --shared-flat \
  --select stop forward_+0.05 forward_+0.10 forward_+0.30 forward_+0.50 \
  backward_-0.10 backward_-0.30 lateral_+0.05 lateral_-0.05 lateral_+0.10 lateral_-0.10 \
  lateral_+0.20 lateral_-0.20 yaw_+0.10 yaw_-0.10 yaw_+0.40 yaw_-0.40 \
  start_stop forward_lateral up_L2 up_L3 up_L4 up_L5 down_L3 down_L5 \
  platform_L3 slope_L5 rubble_L3
for mode in full zero_velocity zero_error zero_both; do
  "$PY" "$T/evaluate_v9_feedback.py" --repo "$PWD" --reference "$REF" \
    --checkpoint "$CKPT" --mode "$mode" --output "$E/feedback_$mode"
done
```

Each feedback mode emits the actual trials in `results.json` and the original estimator samples in `estimator_samples.npz` keyed by case/seed. Column slices are command `0:3`, heading-aligned velocity truth `3:5`, predicted velocity `5:7`, actual increment `7:10`, corrected increment `10:13`, pure integral increment `13:16`, true error `16:19`, estimated error `19:22`, integral-only error `22:25`, residual `25:28`. The first row corresponds to the second control observation. Drop 49 rows to start at t=1 s. Compute each RMSE from the pooled squared differences using the specified group or command, as above. Checkpoints and large raw traces are retained in the local artifact directory.
