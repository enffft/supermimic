# V9 estimator and WM warm-start initialization

The first formal V9 run started on 2026-12-21 from the axial-slip configuration at c37ec7c. The original 145k checkpoint SHA256 is 5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5.

The archived 145k training source matched its recorded input file hashes. The generated WM, state/action bridge, terrain field, robot configuration and asset XML matched V9 byte-for-byte. The 358D input remains state38, action16, previous action16, physical context7, scan273 and wheel features8. Strict model loading restored all parameter and input/output normalization buffers exactly. On 64 real captured states the original and V9 input, state prediction, SE(2) increment, contact and collision logits had maximum absolute differences of zero. The 20 ms control / decimation 4 contract matched. The new Actor and Critic start fresh, target Critic is copied from Critic, and all optimizer states start empty.

The first two stage-1 attempts hit AOT saved-buffer errors at the first repeated-backward gradient diagnostic. The fix uses the existing eager estimator step for per-term diagnostics every 100 successful updates. Normal estimator updates continue on the compiled step. The two failed attempts remain in separate local output directories.

## Stage 1 result

The successful 1500-iteration run collected 3,072,000 transitions and completed 1351 estimator updates, including repeated diagnostics, with zero rejected optimizer updates. Legacy Actor weights and RunningNorm were identical to the source checkpoint. The existing checkpoint cadence saved at 800, 1300 and 1500 because the save interval is measured from the warmup origin.

Independent native MuJoCo evaluation used 30 held-out command cases at seed 2028, with 10 s trajectories and a stop/restart sequence. Estimation statistics use 2–10 s, including 3100 actual low-speed samples (horizontal speed 0.01–0.05 m/s).

| Checkpoint | vx RMSE | vy RMSE | Low-speed vx RMSE | Low-speed vy RMSE | ex RMSE | ey RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 800 | .03651 | .03984 | .02200 | .02009 | .02849 | .03361 |
| 1300 | .03068 | .02462 | .01670 | .01511 | .02090 | .01579 |
| 1500 | .03679 | .02498 | .02543 | .01450 | .03377 | .01722 |

Use checkpoint 1300 for Stage 2 because it has the lowest pooled horizontal velocity RMSE and position-error RMSE across the three candidates, with the strongest low-speed longitudinal estimate. All stop/restart error resets were exactly zero. The selected checkpoint SHA256 is f9b1f6b0b34fb4d179c267f70b73c0d30c097aa2aeda9871d1fe12e13db8f665.

## Stage 2 launch

The 45,000-iteration run was started with `--init-world-model` targeting the original 145k and `--init-estimator` targeting stage-1 model_1300.pt. Fresh Actor, Critic, optimizers, Replay and schedule are used. The 300-iteration WM warmup completed with zero Actor updates. At iteration 350 all four learners were updating normally, with all requested compiled paths active and zero rejected updates.

The detached training process continued after the startup handoff. The completed training and final physical evaluation are documented in [formal training and feedback ablation](formal_training_45000.md). Local run manifest, source audit, pretraining comparisons and process launch script are retained in
`/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/v9_warmstart_run_20261221-104632_SKTa/`.

[Lightweight audit and launch metrics](warmstart_initialization.json).
