# Pure reference tracking design

The V9 reference branch adds `go2w_supermimic.core.reference_tracking` to the pinned learner. The Actor still receives the 265D five-frame proprioceptive history, the 2D Estimator velocity, and the 3D accumulated SE(2) error, giving the existing 270D input. Reference fields are excluded from Actor and Estimator inputs. The Critic receives an additional training-side condition containing reference command, wheel contact targets, and phase summary.

| Term | Weight |
|---|---:|
| Body-frame horizontal velocity | 0.20 |
| Base angular velocity | 0.10 |
| Relative SE(2) motion | 0.15 |
| Leg joint position | 0.20 |
| Leg joint velocity | 0.08 |
| Valid wheel rate | 0.10 |
| Wheel center | 0.05 |
| Contact state | 0.07 |
| Height and roll/pitch | 0.05 |

The bank rotates world-frame linear and angular velocities into each frame's body axes. It subtracts the base position from each world-frame wheel-link origin before applying the inverse base rotation. Physical tracking reads wheel-link origins from MJLab. Imagination computes the same origins from predicted joints, using the same wheel order. The yaw increment used to advance imagined SE(2) poses is a relative angle between successive frames. The angular-velocity target uses the bank's world angular velocity rotated into body axes.

The normalized terms use exponential squared errors with the configured scales. The linear velocity scale is 0.015 m/s. Wheel-rate terms use the `wheel_rate_valid` mask. Measured contact flags enter the reward as 0/1 values. V9 World Model contact logits pass through one sigmoid before entering the same reward.

Replay stores the clip ID, frame and physical pose corresponding to clip frame zero. Both physical tracking and H32 compare motion relative to that origin. At rollout step `h`, the reward compares the predicted state with frame `reference_frame + h + 1` on the same clip, holding the final reference when needed. The yaw error wraps at ±π. The next observation and Critic use the command at the same endpoint frame.

The configured RSI fraction is 40 percent. RSI samples interior frames with four-wheel support across three adjacent frames and room for H32. MJLab writes base and joint positions and velocities during reset, then computes the first observation from the resulting simulator state. The episode origin is recovered by composing the physical spawn pose with the inverse of the sampled clip-relative pose. Ordinary standing resets start at frame zero.
