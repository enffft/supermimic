# V9 architecture correction and GPU validation

The previous CPU-only implementation is recorded in Git commit b866a6c and its original validation JSON. This revision adds recurrent anchors, adaptive rewards, wheel observation noise and the compiled GPU training path.

## Acceptance

- [x] Actor default widths 512/256/128, configurable widths and checkpoint validation.
- [x] Pre-frame Replay anchors, episode/reset masks and estimator version stamps.
- [x] Anchored supervised sequence initialization and online GT label scope.
- [x] Fixed-weight online versus imagination seed equivalence.
- [x] Fixed-shape compiled WM, Critic loss and lambda returns.
- [x] Compiled recurrent imagination and estimator step.
- [x] Low-frequency loss-gradient diagnostics and batched sequence reductions.
- [x] Adaptive leg velocity, posture and wheel-lift penalties.
- [x] Real/shared imagined reward endpoint parity.
- [x] Wheel observation noise of ±0.25 rad/s before 0.05 scaling.
- [x] GPU end-to-end training, saved checkpoint resume and frozen 145k pretraining.
- [x] 64, 512, 1024 and 2048 environment populated-Replay pressure tests.
- [x] V8 opt-off compatibility.
- [x] Reusable acceleration defaults and engineering guide.

## Recurrent initialization

A 560-step native MuJoCo physical observation trace used a zero-output velocity head to expose a sustained commanded motion deficit, then a frozen 145k policy for movement. The first segment used a 0.02 m/s command and held actuator action at zero, the next segment used a zero command, and the final segment used a mixed command. Two recurrent streams used independent artificial episode resets to exercise the ring and reset masks. The ring held 160 rows, so multiple wraparounds occurred. These are engineered consistency cases.

At fixed weights, anchored reconstruction matched every online recurrent state in the sampled rows. The old 50-frame zero-start reconstruction produced up to 0.01994 m position-component RMSE and 2.46e-5 Actor action RMSE with the random test Actor. Stop and restart cleared errors. The new anchors preserved the historical error and GRU state without injecting labels.

For the staleness diagnostic, actual estimator optimizer updates used the recorded physical frames and synthetic targets. The short anchor versus the longest available anchored history error RMSE after 10 updates was 0.000386 in mixed position/yaw units. This measures sensitivity to stale anchors, with the longest available reconstruction as a finite reference. Online states accumulated over a long training run can have greater version age. The seed diagnostic logs mean and maximum age using estimator update counts.

## GPU numerical parity

Identical inputs, model weights, real captured WM windows, recurrent states and five observation noise draws were used. The H32 comparison included the adaptive reward configuration and the new estimator. All compared gradients were finite.

| Kernel | Relative L2 gradient error, eager vs compiled |
|---|---:|
| Fixed-shape WM | 1.32e-7 |
| H32 Actor | 3.47e-7 |
| Critic | 8.66e-8 |
| Lambda returns | 5.83e-8 |
| Estimator | 2.82e-8 |
| H32 micro-batch accumulation vs full batch | 2.42e-7 |

The maximum single-step recurrent-state difference was 1.49e-8. H32 objective absolute difference was 1.19e-7. Critic optimizer delta relative difference was 3.01e-6. Actual Actor optimizer update preserved estimator parameters bit-for-bit. Actual estimator update preserved Actor parameters bit-for-bit.

## Physical GPU tests

| Test | Environments | WM updates | Estimator updates | Actor updates | Critic updates | Rejected |
|---|---:|---:|---:|---:|---:|---:|
| Fresh eager smoke | 32 | 5 | 5 | 5 | 5 | 0 |
| Fresh compiled smoke | 32 | 5 | 5 | 5 | 5 | 0 |
| Compiled resume | 32 | 3 additional | 3 additional | 3 additional | 3 additional | 0 |
| Frozen 145k pretrain | 32 | 0 | 3 | 0 | 0 | 0 |
| Full-size compiled pressure | 2048 | 32 | 8 | 8 | 160 | 0 |

The resume ended with 8 total updates for each learner component. The frozen pretrain verification compared every Actor parameter and RunningNorm tensor to the original 145k checkpoint exactly. The small smoke used a 3/5/4 estimator burn/sequence/batch, and pressure tests used the production 50/100/128 configuration. The CPU mathematical and recurrent reload checks passed.

Real MJLab observations had maximum measured scaled wheel-noise deviation 0.0124142, within the expected ±0.0125. Explicit noise draws matched the imagined frame builder and left physical state unchanged. Actual reward wrappers matched the shared endpoint formula exactly. The controlled nine-case imagined reward test also matched the shared math. See [reward design](adaptive_reward_design.md).

## Inference

The recursive ONNX export matched 12 consecutive PyTorch steps including reset and command transitions, with maximum action difference 2.05e-8. Standard clean and noisy native MuJoCo evaluation completed the entry path. The randomly initialized engineering policy failed the forward test after 3.26 s (clean) and 10 s (noisy). Interactive play uses the same stateful inference path. The GUI window was not exercised.

## Remaining uncertainty

Formal locomotion performance remains unknown. The physical smoke tests are short, and no extended run has assessed allocator stability after the WM event archive fills. Native consistency testing uses deliberately engineered resets and a zero-action deficit segment. An actual sustained obstacle blockage and injected non-finite physics fault were not separately exercised. The ground-truth contact predictions may affect learned recovery gates during imagination. These are follow-up empirical checks for a trained policy.

The [README](README.md) contains pretraining, fresh training, evaluation and export commands. [Acceleration benchmark](acceleration_benchmark.md) and [engineering guide](../../engineering/go2w_training_acceleration.md) contain the exact GPU performance reproduction entry point.
