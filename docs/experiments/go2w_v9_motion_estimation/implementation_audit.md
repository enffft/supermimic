# Implementation audit

## Source generation and entry points

The upstream source is pinned at `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`. V9 development was based on the fully materialized V8 package at SuperMimic commit `b79d7e944974b145f299cca7df3985f6497861e7`.

| File | Integration |
|---|---|
| `tools/go2w_reference/reference_source.py` | Applies motion_estimation.patch after all V8 patches when explicitly enabled |
| `motion_estimation.patch` | Adds motion_estimator.py and modifies the generated policy, train, replay, imagine, training_accumulation and precision_optimization modules |
| `motion_estimation_config.json` | Estimator, sequence sizes, loss weights and deployment-only error settings |
| `v9_training_config.json` | Fresh V9 training defaults inherited from the V8 precision configuration |
| `train.py` | Passes the optional V9 flag through to the actual training entry point and records source/config fingerprints |
| `play.py`, `evaluate.py` | Recover the stateful Actor based on checkpoint schema and reset recurrent state |
| `actor_checkpoint.py` | Exports the full recursive policy and checks 12 consecutive ORT steps |
| `validate_motion_estimation.py` | CPU math, sequence, gradient and compatibility checks |

The opt-off materialization comparison checked 74 generated files byte-for-byte against the original V8 source snapshot. The V8 training patches, reward settings and terrain definitions are reused. No Legged Gym files were involved.

The World Model state, structured dynamics, event archives, privileged terrain scan, Critic inputs, TD(lambda) and original full-return Actor objective were audited. The WM and Critic architecture were preserved. The estimated motion features add recurrence to the Actor while Critic still receives the original privileged state and V8 error. The missing estimator history in Critic is a potential partial-observability limitation.

## Privileged-data boundary

`policy.frame()` selects gyro, gravity, leg positions, leg velocities, wheel velocities, prior action and command. Its input state contains additional physical information that is excluded by those slices. The estimator accepts only the 53D frame and prior predicted recurrent state. The first 50 features feed the GRU. The final command features feed only the error recurrence within the estimator. The Actor receives the blind history and five explicit estimated features.

True linear velocity, actual root position/yaw, the original reward error, terrain information and contact labels reach the dynamics, rewards, Critic or supervision paths. The estimator labels are read only in MotionReplay.loss, and the imagination seed reconstruction reads only frames and episode membership. In particular, the ground-truth displacement and error do not initialize hidden state. The CPU test modifies the privileged height and body velocity while holding the observed slices fixed and verifies identical Actor outputs. Global pose, scan, terrain type, collision and contact labels have no corresponding estimator/Actor input argument. Their influence through physical interactions and WM predictions is expected.

## Checkpoint contract

A V9 training checkpoint contains the original model/Actor/Critic/optimizer fields plus estimator state dict, optimizer, configuration, motion error settings, actor_input_schema, estimator_observation_schema, recurrent_state_schema and estimator update count. The Actor schema is v9_motion_270. Normal resume checks the estimator configuration and Actor schema. Recurrent caches and Replay are reinitialized after a simulator reset. Motion pretraining saves the original 245D Actor and the new estimator under legacy_pretraining_245, allowing estimator-only initialization in a fresh V9 run.

The training manifest records the motion patch SHA256, motion configuration SHA256, training configuration SHA256 and existing V8 source fingerprints. The smoke runs used a distinct shortened motion configuration. Full checkpoint and ONNX files are local artifacts.

## Acceleration and memory

The default uses the validated full-graph compiled single-step imagination, fixed-shape compiled WM, compiled Critic/lambda returns and compiled estimator step. The H32 outer loop retains state and gradients. Estimator reductions batch all supervised time steps, with gradient diagnostics only every 100 successful updates. The existing queued physics scope binds Torch and Warp to the same CUDA stream. Replay sidecar writes and burn-in operations use that scope. GPU pressure and resume tests completed using the same queued stream scope.

For 2048 environments and 512 Replay rows, the entire V9 sidecar is 557 MiB, including 296 MiB FP32 recurrent anchors and 8 MiB int64 estimator versions beyond the earlier sidecar. The actual pressure run allocated 1716 MiB of other Replay storage. Frame gathering and the recurrent anchor copy are bounded by batch and sequence length. The 2048-environment run used 4241.5 MiB peak allocated Torch memory and 7258 MiB peak sampled whole-GPU usage.

The estimator version records the version that emitted the historical state. A seed uses the first valid same-episode pre-frame anchor. A fixed-weight physical trace reproduced online states exactly. The version-staleness experiment remains a finite-history approximation and is documented in the validation report.

See [acceleration benchmark](acceleration_benchmark.md) and [adaptive reward design](adaptive_reward_design.md) for the new numerical and physical tests.
