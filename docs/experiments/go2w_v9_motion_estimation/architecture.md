# Architecture and numerical contract

## Observation and network

At 50 Hz, the observation consists of gyro (3), projected gravity (3), leg position offsets (12), scaled leg velocities (12), measured wheel angular velocities (4), previous applied action (16) and command (3). Wheel order is FL, FR, RL, RR, with angular velocity in rad/s scaled by 0.05. The history is term-major, oldest first within each term. The final frame is selected individually from each term, including the latest command. The existing V8 observation noise is preserved for gyro, gravity, leg position and leg velocity. Each wheel observation adds independent uniform noise of ±0.25 rad/s before the existing 0.05 scaling. The command remains uncorrupted. The same noisy frame feeds the Actor and estimator.

The estimator encoder is 50→128→64 with ELU, followed by GRUCell(64,64). The command is excluded from the encoder. The velocity head is 64→64→2 and predicts horizontal heading-frame velocity in m/s. The residual head receives hidden64, previous and current velocity4, plus integrated transform3, for a 71→64→3 network. Both heads use ELU hidden layers. The residual output uses bounded Tanh, equivalent component limits of 0.05 m/s and 0.1 rad/s, and a single multiplication by the control period. Its final layer begins at zero.

The Actor receives 265 history values, two estimated velocities and three error components, normalized by its existing RunningNorm. The default widths are 512/256/128 and checkpoints validate the configured actual widths. The 16 actions retain the original ordering, scales and Tanh output. Critic widths remain 256/128/64, and WM widths remain 512/512/512.

## Recurrent state

| Packed slice | Contents |
|---|---|
| 0:64 | GRU hidden state |
| 64:66 | Last estimated horizontal velocity |
| 66:67 | Last estimated yaw rate |
| 67:70 | Estimated cumulative SE(2) error |
| 70:73 | Last issued command |
| 73:74 | Initialization flag |

The 74D vector belongs to each environment independently. Reset clears that environment's vector before consuming the new frame. The first observation initializes the GRU and velocity without assigning a completed motion interval.

For each valid subsequent observation, the estimator uses the midpoint of previous and current estimated heading-frame velocity and attitude-compensated yaw rate to form a constant body-twist SE(2) increment. The midpoint exponential is exact for a constant twist. Gravity determines roll and pitch. The yaw-rate formula is `(sin(roll)*gyro_y + cos(roll)*gyro_z)/cos(pitch)`, with the existing WM numerical guard near the pitch singularity. Ground-truth horizontal velocity is constructed from the simulator body velocity via the yaw-free roll/pitch rotation. The original V8 body-frame velocity reward has its existing semantics.

The residual is interpreted as a Lie algebra increment in the current integrated endpoint frame and composed on the right. Both actual and commanded increments are expressed in the starting heading frame of their respective SE(2) transforms. Translation fields store the transform translation in metres. Angles store wrapped radians.

## Error feedback

Let A be the corrected actual increment and C=Exp(command_prev*dt) the previous command increment. E is the relative transform from actual to reference. It evolves as

```text
E_decayed = Exp(diag(alpha_position, alpha_position, alpha_yaw) Log(E))
E_next = inverse(A) * E_decayed * C
alpha = exp(-dt / tau)
```

The final translation has Euclidean norm at most 0.1 m, and yaw is wrapped and limited to ±0.2 rad. Both decay constants start at 3 s. The output uses the SE(2) transform translation and yaw components. Positive longitudinal error means the estimated motion has fallen behind the reference. With no rotation, the recurrence reduces to decayed previous error plus commanded minus estimated displacement.

A command is considered zero when the maximum absolute value of its three axes is at most 1e-6. A current zero command clears the error immediately. Starting after zero also clears the error. Single-axis zero commands preserve cross-axis feedback, and the GRU continues to update during stops.

## Timeline and supervision

```text
current observation at t
    → update estimator with previous recurrent state
    → integrate completed interval [t-1, t]
    → update error using command[t-1]
    → apply current command's stop/restart logic
    → Actor(history[t], estimated velocity[t], error[t])
    → physical action[t] or WM action[t]
```

The real training loop records the completed displacement from the previous valid physical transition. A reset or recovery clears this interval. The V9 GT error label uses the same recurrence, decay and caps with the measured displacement. The original V8 reward error is independent, retaining its own terrain-conditioned settings. Only the estimate enters the Actor.

The 53D frame and eight labels (velocity2, completed displacement3, V9 GT error3), episode ID and reset flag are stored alongside the existing Replay. Each row also stores the online pre-frame 74D recurrent anchor and its estimator version. The sidecar is outside the WM event archives. Estimator supervision uses 50 burn-in frames and 100 differentiable frames by default. Reset boundaries restart the state and mask increment supervision. Ring indexing follows logical chronology.

The losses are SmoothL1 for velocity divided by 0.3 m/s, single-step relative transform difference divided by 0.006 (m or rad), and cumulative error divided by 0.1 (m or rad). Residual regularization uses the squared residual divided by 0.001 (m or rad). Initial weights are 1, 1, 1 and 0.01. The four unweighted losses and corresponding gradient norms are logged separately.

## Imagination and gradient ownership

Each imagination seed gathers up to 50 preceding real frames plus the seed itself. It loads the detached online recurrent anchor immediately before the first valid frame, then uses current estimator weights to refresh the sequence. Padded and cross-episode rows have no effect. Stored reset flags clear the anchor at episode boundaries. The estimator supervision uses the same anchoring scheme, preserving the historical scope of the online GT error label. At fixed weights the new reconstruction reproduces the online state. Historical anchors can have been produced by older estimator weights, and the learner logs their version age. Online caches advance causally and may span estimator optimizer updates.

During H32, the WM predicts physical state, the existing blind frame builder constructs the next observation, and the estimator advances the GRU, velocity and error. The recurrent vector stays in the autodiff graph until the complete Actor rollout ends. The real and seed caches are detached at the optimization boundary.

WM, target Critic and estimator weights are frozen during the Actor update, while their input derivatives remain active. The estimator has an independent Adam optimizer, trained on real sequences only. Mirror consistency applies the existing observation/action permutation, plus signs (+,−,+,−,−) for vx, vy, ex, ey, eyaw. The GRU hidden state remains internal.

## Deployment

The recurrent ONNX inputs are history[B,265], recurrent[B,74] and reset[B] (boolean). Outputs are actions[B,16] and next_recurrent[B,74]. Start with a zero state per robot and feed the returned state into the next 20 ms step. Reset marks an episode or physical state discontinuity. Zero command clears the error through the estimator's regular recurrence. The external caller supplies measured, scaled observations using the original history schema.
