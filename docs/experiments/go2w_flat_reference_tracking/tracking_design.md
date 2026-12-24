# Pure reference tracking design

The V9 reference branch adds `go2w_supermimic.core.reference_tracking` to the pinned learner. The Actor still receives the 265D five-frame proprioceptive history, the 2D Estimator velocity, and the 3D accumulated SE(2) error, giving the existing 270D input. Reference fields are excluded from Actor and Estimator inputs. The Critic receives an additional training-side condition containing reference command, wheel contact targets, and phase summary.

| Term | Weight |
|---|---:|
| Heading-frame linear velocity | 0.20 |
| Base angular velocity | 0.10 |
| Relative SE(2) motion | 0.15 |
| Leg joint position | 0.20 |
| Leg joint velocity | 0.08 |
| Valid wheel rate | 0.10 |
| Wheel center | 0.05 |
| Contact state | 0.07 |
| Height and roll/pitch | 0.05 |

The normalized terms use exponential squared errors. Reference yaw rate is rebuilt from adjacent wrapped reference yaw differences. Physical and imagined base velocity and wheel-center terms use the same base-local coordinate convention. The low-speed linear scale is 0.015 m/s, preserving a distinction between standstill and 0.01 to 0.05 m/s motion. Wheel-rate terms are masked by `wheel_rate_valid`. Physical contact uses measured wheel contacts and imagination uses the World Model contact logits.

Replay stores `reference_id`, `reference_frame`, `reference_valid`, and the physical reference-origin pose. H32 extracts one contiguous `[current, next 32]` slice before imagination. The reward at horizon step `h` compares the predicted state with the target at `reference_frame + h + 1`. It never independently searches for a closest phase inside H32.

RSI is reset-only. The initial allocation is 40 percent reference resets and 60 percent ordinary standing resets. Reference RSI writes base pose, base velocity, leg positions and velocities, and wheel velocities together. Normal stepping never writes reference qpos or qvel.
