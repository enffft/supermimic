# Motion Bank design

The full flat bank is generated from integer command indices. It contains only
single-axis commands and one standing clip.

| Category | Range | Count |
|---|---:|---:|
| Forward/backward | `-0.50..1.00 m/s`, step `0.01` | 150 |
| Lateral | `-0.40..0.40 m/s`, step `0.01` | 80 |
| Yaw | `-1.00..1.00 rad/s`, step `0.01` | 200 |
| Standing | zero command | 1 |

Zero is removed from each nonstanding range. The diagonal planner keeps
`FL+RR` and `FR+RL` as alternating swing groups. Forward and backward clips use
four-wheel rolling. The existing five-point Hermite, analytic IK, FK, wheel
rate, support, collision, mirror, and quality checks remain the source of
kinematic admission decisions.

Slow clips are extended to 12 seconds for very slow forward motion and 20
seconds for slow lateral and yaw motion. Their saved arrays are allowed to have
different lengths. The runtime Motion Bank pads them on the final state while
retaining per-clip lengths for phase and termination indexing.

The manifest keeps `validation_level: kinematic_only` and
`physics_validated: false`. Dynamic diagonal candidates remain explicitly
marked as candidates.

## Generated bank result

The full generation completed on 2026-12-24 with 431 saved clips and 142,731
audited frames. The result contains 151 qualified clips, 280 dynamic diagonal
candidates, and zero rejected clips. Forward/backward and standing clips are
qualified. All lateral and yaw clips are retained as dynamic diagonal
candidates with the explicit `dynamic_diagonal_support` reason.

The lightweight committed reports are under `data/manifest.json`,
`data/quality_summary.json`, `data/quality_report.csv`, and
`data/generation_config.yaml`. The compressed NPZ bank remains in the local
`data/go2w_motion_bank` artifact directory.
