# Adaptive wheel-leg motion penalties

The subsequent pure-omni release and axial-slip reward are documented in [axial slip and training readiness](axial_slip_and_training_readiness.md). This file records the preceding optimization experiment.

## Source audit

Reference implementation `uw_rl_mjlab` at `94636af2718b60d6d4202e2655b4fd1533a6df8c` defines `adaptive_leg_motion_penalty` in `src/tasks/velocity/config/go2w/mdp/wheel_rewards.py`. It uses mean squared leg velocity, tilt and wheel contact fraction. Its tilt interval is 0.08–0.30 and contact target is 0.85. The original V8 SuperMimic already contained these terms.

| V8 reward | Weight | Existing gate |
|---|---:|---|
| leg_posture | −0.4 | Hip offsets weighted ×2, terrain hip scale 0.25–1.0, thigh/calf local relief scale 0.125–1.0. Flat pure omni hip/leg scales 0.3/0.7. |
| rolling_leg_motion | −0.12 | Mean squared leg velocity, local terrain flatness and rolling command gate, tilt relaxation to 0.2. |
| unnecessary_wheel_lift | −0.2 | Squared positive wheel clearance above 5 mm, local terrain and command rolling gate. |
| wheel_velocity_tracking | 0.1 | Negative Huber loss with flat terrain, straight nonzero commands, contact fraction and local flatness. |
| standstill | −2.0 | Near-zero command base/wheel velocity suppression. |

V8 has no additional independent leg-velocity penalty. V9 reuses these existing rewards. The precision tracking and true cumulative-motion reward, torque, action-rate, pose stability, joint limits and collision/termination objectives retain their existing formulas and weights.

## V9 gate

The motion configuration contains `adaptive_leg_motion`. Set enabled=false to recover the V8 reward formulas.

The gate combines the terrain category and local relief, a smooth tilt/contact recovery scale, and a continuous lateral/yaw demand scale. The components combine by minimum followed by a 0.2 lower bound. Full omni command release is 40%, with thresholds 0.05 m/s and 0.10 rad/s. The old hard pure-omni switching is replaced with continuous demand for these three costs. This preserves positive leg-motion and lift costs even during side/yaw motion. Hip geometry weighting and local thigh/calf relief are retained with a floor.

Leg-motion recovery uses the maximum of tilt and contact relaxation. The lift cost uses terrain, tilt and command only, preventing direct relief from loss of contact. On full stop the leg gate uses tilt-only recovery with a 0.5 floor and the lift gate uses local terrain. Existing standstill suppression remains active. These choices bound recovery incentives while allowing support changes and obstacle motion.

| Test condition | Leg motion scale | Wheel lift scale |
|---|---:|---:|
| Stable straight | 1.0 | 1.0 |
| Lateral | 0.6 | 0.6 |
| Yaw | 0.6 | 0.6 |
| Moderate mixed | 0.8 | 0.8 |
| Tilted slope | 0.382 | 0.382 |
| Stair support transition | 0.2 | 0.2 |
| Flat, no wheel support | 0.2 | 1.0 |
| Flat stop | 1.0 | 1.0 |
| Flat stop without support | 1.0 | 1.0 |

The real reward wrappers pass true wheel-ground contact flags. The imagined endpoint receives the mean sigmoid contact prediction. Both invoke the shared tensor functions. Actual MJLab physical endpoint reward wrapper differences were zero, and the controlled real/shared-imagined calculations matched at all nine test rows. The contact fractions remain privileged reward/WM quantities.

These initial gates were validated numerically and in short physical training runs. Their effect on learned gait, lateral wheel unloading, obstacle success and reward exploitation requires formal policy training and physical evaluation.
