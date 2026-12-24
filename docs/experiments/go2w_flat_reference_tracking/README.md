# Go2W flat reference tracking

This profile adds a flat-only pure reference-tracking mode for the Go2W
SuperMimic task. It uses the existing kinematic Motion Bank for reward targets,
reference phase management, and reset-time RSI. The Actor receives the existing
proprioceptive history and command path. Reference states are not written into
the simulator during normal stepping.

The full Motion Bank and a one-iteration GPU engineering smoke are included in
the reports. The formal 45,000-iteration training run and learned policy
evaluation are still pending.

## Generate the full flat Motion Bank

Run from the repository root with a clean output directory.

```bash
uv run python -m tools.go2w_motion.generate \
  --config tools/go2w_motion/full_flat_config.yaml \
  --gait diagonal \
  --output-dir data/go2w_motion_bank
```

The configuration creates 150 forward/backward, 80 lateral, 200 yaw, and one
standing trajectory. Slow lateral and yaw clips use longer frame-grid durations.
Every clip is retained with `qualified`, `candidate`, or `rejected` status.
The root of the generated bank contains `manifest.json`, `quality_summary.json`,
and `quality_report.csv`.

## Inspect the bank

```bash
uv run python -m tools.go2w_motion.quality_check \
  --dataset data/go2w_motion_bank

uv run python -m tools.go2w_motion.viewer \
  --dataset data/go2w_motion_bank \
  --motion lateral_left_vy_002 \
  --visual-model ../go2w-supermimic-reference/go2w_supermimic/robot/model/go2w.xml
```

Add `MUJOCO_GL=egl --video /tmp/go2w-reference.mp4` to the viewer command for
headless video export.

## Launch the training profile later

Scratch initialization is the default.

```bash
uv run python tools/train_go2w_reference_tracking.py \
  --output runs/go2w_flat_reference_tracking_scratch
```

The two explicit warm-start variants are:

```bash
uv run python tools/train_go2w_reference_tracking.py \
  --output runs/go2w_flat_reference_tracking_wm \
  --wm-warmstart /path/to/world_model.pt

uv run python tools/train_go2w_reference_tracking.py \
  --output runs/go2w_flat_reference_tracking_actor \
  --actor-warmstart /path/to/actor.pt
```

Use `--dry-run` to materialize the configuration and initialize the environment
without entering the learner loop.
