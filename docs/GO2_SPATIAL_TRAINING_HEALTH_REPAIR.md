# 2026-12-18 Contact Tracker training health repair (candidate)

Baseline a28df722 (six-hour report, actual training source 49931389 plus local capacity/recovery changes). No reward, contact planner, PSPI allocation, success thresholds, actor architecture, physics or action mapping changes.

## Evidence
* RSL-RL v5.5.1 native PPO updates the LR on every minibatch, with a hard-coded 1e-2 maximum. U61 ended at 3.844e-3, U62 probe KL 2.54e6, U63 28,520 normal 20-degree collisions. The earlier U101 incident reproduces the ordering. Causality of LR alone is not established.
* Native PPO clips gradient norm but does not reject a large finite parameter update. The old wrapper only logged KL after accepting all optimizer steps.
* MJWarp clears dynamic sensors on reset; CPU forward produces large transient forces. The known settled standing pose has all sphere centers ~20.7–21.0 mm above the floor (radius 22 mm), so contact bits can be initialized geometrically, while reset force must not be mistaken for measured support. Normal reset uses zero force on both backends until actual stepping. PSPI and full Resume retain snapshots.
* U1–61 collected ~8M control transitions without a ground visit. The fixed sequence starts around x=-0.725m, while reset varies from -0.85 to -0.60m. At nominal reset the spatial selector commands node 3, not the first single-foot transfer. Ground Hold also loses the swing-foot contribution on liftoff. These are separate hypotheses, not proven causes.

## Changes
* Cap native adaptive LR at 1e-4 immediately before every Adam step, synchronize algorithm and param groups.
* Probe unchanged rollout observations after every optimizer step, with no Gaussian sampling. Abort thresholds: mean KL 0.5 or any row KL 10 (diagnostic engineering choices, not native desired KL 0.01). Restore Actor, Critic, and Adam state to before the entire update, clear rollout storage, skip promotion, stop and save the restored policy with post-rollout simulator state. Rejected iteration is logged as attempted, not accepted. Do not automatically retry. Record actual LR and fixed-probe KL per optimizer step. This is not a proof that all states remain healthy.
* Stop after three consecutive high-collision/sub-200ms normal-start windows or 30 minutes without any physical visit/front support. Keep the existing 20-minute warning. Preserve prior run artifacts.
* Old checkpoint playback remains compatible; legacy training Resume is rejected deliberately because its run configuration lacks guard settings. Start from random initialization.
* Added pure torch guard regressions and CPU/CUDA standing/partial reset tests. GPU integration tests and long-run learning are not yet executed.

## Local verification (on the existing go2_unilab host)
Preserve and reconcile uncommitted capacity/recovery changes before applying this branch. Verify actual constraint_capacity=256 as in the six-hour run; the candidate does not recreate unknown local diffs.

```bash
conda activate go2_unilab
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pytest -q tests/test_push_elevator_training_health.py tests/test_push_elevator_contact_tracker.py
python -m supermimic.push_elevator.contact_tracker.cli train \
  --backend mjwarp --envs 4096 --minutes 60 --updates 150 \
  --checkpoint-interval-minutes 1 --log-dir logs/go2_spatial_guarded_pilot
```

Do not start a multi-hour run until the 150-update pilot has passed the previous collapse intervals, remains physically safe, and records meaningful ground progress. If optimization is healthy but the first ground visit is absent, compare fixed-start versus randomized start; log first-lift, target-foot displacement, loads, each of the four errors, physical matching masks, and reward components. Test a short single-foot target from the actual standing pose and compare freeze/lift/swing/land rollouts with identical physics. Only then decide whether to align the initial sequence or alter swing reward. Additional actual minibatch ratio/clip fraction and pre-clip gradients require instrumenting native PPO; this candidate records fixed-probe KL and actual LR, not those native internal quantities.
