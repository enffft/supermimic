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

Eager recurrent imagination is explicit. The V9 trainer rejects requested compiled imagination because the new recurrent state graph and compiled kernel have not been validated together. The shipping configuration selects fixed-shape eager WM and eager Critic/lambda returns. The existing queued physics scope binds Torch and Warp to the same CUDA stream. Replay sidecar writes and burn-in operations use that scope. GPU stream ordering is pending physical GPU validation.

For 2048 environments and 512 Replay rows, the 53 FP32 frame values, eight FP32 labels, int64 episode ID and boolean reset flag add approximately 253 MiB. The 4096×51×53 FP32 Actor burn-in frame gather adds approximately 42.2 MiB before transient tensors. A 128×150×61 FP32 estimator frame/label gather uses approximately 4.5 MiB before masks and autograd activations. The sidecar is stored once per transition and excluded from event archives. These are storage calculations. GPU peak memory, compilation, throughput and long-run stability still require measurement.

The implementation uses short seed burn-in and detached online caches across estimator optimizer updates. The corresponding error approximation should be quantified on a longer real trajectory before selecting a training budget.
