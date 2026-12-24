# Pure reference tracking design

The `reference_tracking` owner switches the Go2W reward to the normalized
reference terms in `src/unisupermimic/tasks/velocity/go2w/reference_tracking.py`.
The initial weights are the requested values and sum to one.

| Term | Weight |
|---|---:|
| Heading-frame linear velocity | 0.20 |
| Base angular velocity | 0.10 |
| Relative SE(2) transition | 0.15 |
| Leg joint position | 0.20 |
| Leg joint velocity | 0.08 |
| Valid wheel rate | 0.10 |
| Wheel center | 0.05 |
| Contact state | 0.07 |
| Height and roll/pitch | 0.05 |

Each term uses an exponential of a dimensionless squared error. Relative SE(2)
uses the transition displacement and yaw change between adjacent reference
frames. Wheel-rate loss is masked by `wheel_rate_valid`. Contact uses the
reference contact mask and a differentiable flat-ground wheel-height contact
probability for imagined states.

The pure branch bypasses the ordinary velocity, posture, rolling, slip,
obstacle, standstill, torque, and action-rate optimization terms. Physical
limits, fall termination, severe collision termination, and numerical checks
remain owned by the environment.

Replay stores `reference_clip`, `reference_frame`, and `reference_valid`. H32
imagination gathers the next 32 frames as one contiguous tensor slice. The
first predicted state is compared with `reference_frame`, which is the next
reference frame after the replay state. The frame is never independently
reselected inside the imagination horizon.

RSI is reset-only and initially selects 40 percent of environments. RSI writes
the reference joint positions, base pose, and reference velocities together.
The other 60 percent start from the ordinary standing state and begin at frame
zero. Neither path writes reference state during normal stepping.
