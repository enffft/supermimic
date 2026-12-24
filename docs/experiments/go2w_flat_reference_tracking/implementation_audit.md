# Implementation audit

The formal path is the pinned V9 source materialized by `tools/go2w_reference/reference_source.py`. The new `reference_tracking.patch` is applied after the existing V9 motion-estimation patch.

- `reference_source.py` applies the persistent reference-tracking patch to the pinned checkout.
- `train.py` resolves the existing Motion Bank and pure tracking configuration and records their identities in materialized metadata and checkpoints.
- `reference_tracking.py` provides padded GPU bank tensors, exact command lookup, contiguous phase extraction, adjacent-frame yaw construction, local-frame SE(2) targets, reward terms, reference conditions, and reset-only RSI.
- Replay stores reference clip, frame, validity, and origin-pose fields.
- The V9 Actor, GRU Estimator, Velocity Head, Residual Head, recursive Replay anchors, wheel noise, fixed-shape WM, compiled imagination, Critic, and lambda-return paths remain in use.
- The pure branch bypasses the old task reward for imagination and physical reward accounting. Environment actuator limits, fall termination, non-wheel collision termination, and numerical recovery remain active.
- Motion Bank state is never used as a World Model transition or an Estimator label.

The 4-environment complete-chain test executed WM, Estimator, H32 imagination, Actor, Critic, Target Critic, phase-contiguous reference extraction, and checkpoint saves. A checkpoint restore test loaded `model_80.pt` and completed the resumed physical step. The 2,048-environment test executed the requested fixed-shape FP32 queued path with 4,096 imagination samples, 1,024 micro-batches, H32, compiled WM, compiled Critic loss, and compiled lambda returns.
