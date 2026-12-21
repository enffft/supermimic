# V9 axial slip, omnidirectional reward release and fresh training

## Wheel-axis slip

The new flat-terrain-only reward uses the ideal cylinder support-point velocity. In the base frame, the wheel collision centre is computed from the actual Go2W asset (hip X axis, thigh/calf Y axes, 0.213/0.2264 m links, signed 0.0955+0.0508 m lateral offset). The analytical joint derivative gives the relative centre velocity. Adding base linear velocity and base angular velocity crossed with the centre gives its absolute velocity. Wheel angular velocity includes base rotation, hip rotation, thigh/calf rotation and wheel spin.

Projected gravity defines the flat-plane normal. The ideal support point is offset from the centre by the downward radial vector of length 0.086 m and the lower cylinder rim offset of 0.026 m. A horizontal axle uses the mid-tread point. The wheel's rigid-body contact velocity is projected onto the axle's ground-tangent projection. The actual contact point can vary within the solver's contact manifold. The flat-plane analytical support point is therefore an approximation that was checked against MuJoCo contact-point Jacobians.

The shared penalty is the fixed four-wheel average of contact-weighted normalized Huber losses at 0.1 m/s scale. The weight is −0.05 and the existing reward manager/imagination dt convention applies. Actual contact flags are in FL, FR, RL, RR order; imagination uses each corresponding sigmoid contact prediction. The direct contact gate is detached during Actor optimization to avoid an incentive to lower predicted contact probability at a fixed slipping velocity. On the real-state fixture, the undetached gate's L2 gradient would be 0.09383; the implemented direct gate gradient is absent. Gradients through wheel kinematics remain active.

Centres and centre velocities matched MuJoCo geom positions and point Jacobians to floating-point precision. Single actual contact-point axial velocity RMSE relative to the analytical estimate was at most 0.00262 m/s across the tested conditions. The model is restricted to flat terrain, where the normal approximation is supported by the test.

## Frozen 145k physical replay

Native MuJoCo, same robot asset, seed 2026, 50 Hz control, 10 s per command. Statistics use samples from 2–10 s. The original Actor SHA256 is `5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5`. Contact RMSE pools actual contact-wheel samples. Contact-point velocities for a wheel with multiple active contacts are averaged for the per-wheel statistics.

| Command (vx, vy, wz) | Actual target-axis mean | Contact axial slip RMSE (m/s) | Mean contact fraction | Mean weighted slip reward |
|---|---:|---:|---:|---:|
| +0.30, 0, 0 | 0.318 | 0.00013 | 1.000 | −0.00000 |
| 0, +0.02, 0 | 0.002 | 0.00012 | 1.000 | −0.00000 |
| 0, −0.02, 0 | −0.003 | 0.00012 | 1.000 | −0.00000 |
| 0, +0.05, 0 | 0.046 | 0.08426 | 0.765 | −0.00773 |
| 0, −0.05, 0 | −0.039 | 0.07576 | 0.776 | −0.00693 |
| 0, +0.20, 0 | 0.202 | 0.18901 | 0.492 | −0.01729 |
| 0, −0.20, 0 | −0.211 | 0.17042 | 0.524 | −0.01532 |
| 0, 0, +0.10 | 0.020 | 0.01877 | 0.991 | −0.00062 |
| 0, 0, −0.10 | −0.030 | 0.02526 | 0.978 | −0.00101 |
| 0, 0, +0.40 | 0.398 | 0.09514 | 0.754 | −0.00983 |
| 0, 0, −0.40 | −0.405 | 0.09315 | 0.779 | −0.00929 |
| +0.20, +0.10, +0.25 | (0.180, 0.098, 0.281) | 0.13821 | 0.638 | −0.01457 |

The low-slip ±0.02 lateral cases barely moved, and ±0.10 yaw response was weak. The conventional lateral and yaw cases show finite rolling support changes and considerable axial contact slip. The largest mean absolute weighted slip cost was 0.01729 per unscaled reward evaluation. The corresponding mean linear/angular tracking rewards were 1.300/1.675. Keep the initial −0.05 weight for light guidance. The full per-wheel RMSE, accumulated absolute distance, support/airborne time, transitions, leg motion statistics and comparison errors are in [axial_slip_validation.json](axial_slip_validation.json). These are measurements of the frozen legacy policy. The effect of the new reward on learned motion will be evaluated following training.

## Pure omni release

A configurable `release_pure_omni` switch restores zero rolling-leg-motion and wheel-lift costs for every pure lateral or pure yaw command above 1e-6. The release is applied after the adaptive floor. Joint posture retains its nonzero recovery/terrain gates with additional flat pure-omni caps of 0.3 hip and 0.7 thigh/calf. Mixed commands retain the continuous V9 gate.

| Case | Old leg velocity/lift gate | New leg velocity/lift gate | New hip/thigh-calf posture scale |
|---|---:|---:|---:|
| Straight 0.30 | 1 / 1 | 1 / 1 | 1 / 1 |
| Lateral 0.02 | .84 / .84 | 0 / 0 | .30 / .70 |
| Lateral 0.05 or 0.20 | .60 / .60 | 0 / 0 | .30 / .60 |
| Yaw 0.02 | .92 / .92 | 0 / 0 | .30 / .70 |
| Yaw 0.10 or 0.40 | .60 / .60 | 0 / 0 | .30 / .60 |
| Mixed .20/.025/.05 | .80 / .80 | .80 / .80 | .80 / .80 |
| Tilted slope | .382 / .382 | .382 / .382 | .382 / .382 |
| Stair local relief | .20 / .20 | .20 / .20 | .20 / .20 |
| Flat half support | .671 / 1 | .671 / 1 | .671 / .671 |
| Flat stop | 1 / 1 | 1 / 1 | 1 / 1 |

Checks used the actual before/after cost functions. Real MJLab wrapper and imagined shared endpoint slip cost matched exactly. Disabling axial slip and pure-omni release restores the preceding V9 reward behavior.

## Fresh learning rates

Historical scratch evidence is in [60k evaluation](../go2w_reference_reproduction/long_run_evaluation.md) and [training data](../go2w_reference_reproduction/data/long_run_training.json). That run completed 59700 Actor updates and passed 27/27 evaluation cases. V9 fresh training adopts base LR 2e-4, Actor scale 0.3, ramp 1000, hold 20000, cosine decay 20000, final fraction 0.2 and warmup 300. Estimator LR remains independently 1e-4.

| Actor age | Actual code LR |
|---:|---:|
| 0 | 6e-8 |
| 99 | 6e-6 |
| 499 | 3e-5 |
| 999–20000 | 6e-5 |
| 25000 | 5.2971e-5 |
| 30000 | 3.6e-5 |
| 35000 | 1.9029e-5 |
| ≥40000 | 1.2e-5 |

[Computed schedule curve](actor_learning_rate.pdf). The scheduler resolves −1 to initial warmup end (iteration 300). Warmup has zero Actor optimizer updates. Full resume restores the saved schedule origin when −1 is requested, so the ramp does not restart. Global iteration age includes rejected optimizer updates and the Replay-refill interval on resume. This is the existing iteration-based schedule. Actual resumed small smoke used origin 7 and LR 9e-7 after global step 22, consistent with age 14. The new logging includes the four optimizer rates. Stage 2 smoke confirmed WM/Critic 2e-4 and estimator 1e-4.

## GPU verification

RTX 4070 SUPER, 12 GiB, FP32 queued, full compiled WM/imagination/Critic/lambda/estimator paths.

| Run | Env count | WM updates | Estimator updates | Actor updates | Critic updates | Rejected |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 32 | 5 | 5 | 5 | 5 | 0 |
| Resume | 32 | 3 additional | 3 additional | 3 additional | 3 additional | 0 |
| Frozen legacy pretrain | 32 | 0 | 3 | 0 | 0 | 0 |
| Fresh with pretrain estimator | 32 | 3 | 3 | 3 | 3 | 0 |
| Full-size pressure | 2048 | 32 | 8 | 8 | 160 | 0 |

The full-size run allocated 512 Replay rows, collected 150 rows before the first update and reached 157 populated rows. It used batch 4096 / micro 1024 / H32 and the production 50+100 estimator sequence. Stable last-five-update rate was 2296.3 transitions/s, approximately 6.9% below the prior 2466.4. Sampled whole-GPU peak was 7202 MiB versus 7258 MiB previously. Both are short profiled runs, and the new reward and LR differ intentionally. Actual 2048 training used finite losses and gradients. Eager/compiled H32 Actor gradient relative L2 error was 3.48e-7, full/micro-batch error was 2.35e-7, and WM error was 1.07e-7. The new H32 test included the slip reward. The real-state physical gradient test has finite nonzero gradients with respect to all requested state groups. The legacy Actor and RunningNorm matched exactly after the small pretrain. Both optimizer-isolation checks passed.

## Two-stage execution

Run from the checkout with the existing environment. These commands prepare future training; evaluation of the full learned estimator and policy remains pending.

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
PY="$A/venv/bin/python"
REF=/home/yifeiy/ws_go2_unilab/go2w-supermimic-reference
T=tools/go2w_reference
LEGACY="$A/training/omni_precision_joint_20261216_seed0/model_46900.pt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
common=(--reference "$REF" --aligned --execution queued
  --optimization-config "$T/precision_optimization_config.json"
  --motion-estimation-config "$T/motion_estimation_config.json"
  --config "$T/v9_training_config.json" --profile-every 0)

# Stage 1 (1500 iterations)
PRE="$A/training/v9_axial_estimator_pretrain"
"$PY" "$T/train.py" "${common[@]}" --profile "$PRE/profile.json" -- \
  --estimator-pretrain-only --no-actor-observe-wheel-velocity \
  --init-actor "$LEGACY" --iterations 1500 --save-interval 500 --output "$PRE"

# Independent physical estimator validation (seed 2028, command changes)
"$PY" "$T/evaluate_v9_axial_slip.py" --reference "$REF" --checkpoint "$LEGACY" \
  --estimator "$PRE/model_1500.pt" --seed 2028 --seconds 10 --discard 2 \
  --output "$A/v9_axial_estimator_heldout"

# Stage 2 (45000 iterations, random Actor)
OUT="$A/training/v9_axial_fresh"
"$PY" "$T/train.py" "${common[@]}" --profile "$OUT/profile.json" -- \
  --init-estimator "$PRE/model_1500.pt" --output "$OUT"
```

The short stage-1 checkpoint was independently evaluated with physical trajectories and command changes using seed 2028. The resulting eight RMSE components (horizontal velocity2, SE(2) increment3 and accumulated error3) are recorded per case in the JSON. The eventual full estimator should be evaluated using the same entry point before joint training. A small stage-2 GPU run successfully loaded the pretrain weights and optimized all four components. The 1500/45000 iteration runs are prepared and remain unlaunched.

Local evidence, raw per-wheel CSV, physical-state fixtures, configurations, profiles and weights are in `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/v9_axial_slip_Dfr1OW/`. Engineering readiness has passed the short compiled GPU tests. Learned gait and long-run performance remain open empirical results.
