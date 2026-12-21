# Go2 90° wall and button AnyMotion probe

2026-12-21. SuperMimic baseline `63105bedcf572182547afca96d0c272fd74cb978`; AnyMotion `5c5a24ddf89998cc13be3d249146c6f9efbb98b3`. All pilots used the local Go2 model, CPU single-threaded optimization, and separate scratch environments. Existing training files and architecture were preserved.

## Result

[Full kinematic video](standing_to_button_preview.mp4) shows normal standing, the historical ground approach, first-front-foot support, the AnyTO second-front-foot transfer, an additional brace-height connector, holding, an AnyTO FL press at a 1.0 m button, and return to dual support. The scene has a vertical wall and two real button geometries. The displayed button displacement is prescribed based on the robot configuration. It is not evidence of successful physical actuation.

| Check | Result |
| --- | --- |
| Reference samples at 50 Hz | 2406 |
| Reference duration | 48.12 s |
| Forbidden-contact frames | 0 |
| Minimum head/calf clearance | 3.68 mm |
| Minimum joint margin | 0.0306 rad |
| Maximum prescribed button travel | 2.906 mm |

The ground sequence and two higher wall-support steps use existing IK and static equilibrium planning. The second-front-foot step and press are new AnyTO Hermite–Simpson solutions. The composite path is not a single jointly optimized full-body trajectory. Its speed and sequential stepping are a preliminary motion reference rather than a natural dynamic gait.

## Model and optimization

The compiled native Go2 rigid-body tree was exported using the actual MuJoCo link inertias, frames and joint armatures, and checked against MuJoCo in 26 pose/velocity/acceleration cases. The mass is 15.2084 kg, with 19 configuration and 18 velocity coordinates. Maximum differences in foot FK, Jacobian, RNEA and radius-offset contact wrench were respectively 2.22e-16 m, 3.33e-16, 8.53e-14 and 1.60e-14. See [model audit](go2_probe.json).

The pilot uses the upstream AnyTO rigid-body and collocation implementation directly. Its custom contact constraints place forces at the physical sphere-surface point, use the appropriate ground/wall normals and friction pyramids, enforce joint and actuator bounds, and constrain actual primitive clearance against the planes. It uses the historical transition as a warm start. Unlike a full contact-compliant optimizer, the pilot uses prescribed contact modes and ideal contact-force variables. Dense validation includes MuJoCo contact detection and independent RNEA, but the optimization does not contain the complete MuJoCo soft-contact dynamics or the moving button spring.

| Solver experiment | Result | Solve time | Dense peak torque ratio | Dense base force / moment residual |
| --- | --- | ---: | ---: | ---: |
| Historical nominal second-foot transfer | Converged | 4.51 s | 92.6% | 0.129 N / 0.302 Nm |
| Second-foot transfer from real prior rollout snapshot, adjusted stance anchors/load margins | Converged | 3.92 s | 86.9% | 0.182 N / 0.354 Nm |
| Press with fixed pose and deterministic actor action envelope | Locally infeasible | 2.10 s | — | — |
| Press with physical PD-command limits | Converged | 2.80 s | — | 0.0233 N / 0.0765 Nm |
| Press with added adjacent-button clearance | Acceptable solution | 5.70 s | — | 0.0245 N / 0.0687 Nm |

The second-foot solutions are feasible at the collocation nodes within solver tolerances. Dense audits show residuals above the old static moment threshold, small PD-target excess under the actor action envelope (1.9/3.1 mrad), and 0.79 N peak friction-cone excess for the measured-start variant. They are dynamic candidates, not certified continuous-time solutions. The button press solution uses a physical position-command envelope instead of the deterministic actor's default ±1.30 rad residual envelope. The original target's static rear-thigh command requires normalized action up to 1.13, so this distinction is consequential. The button force is imposed as an ideal final normal-load range, not a simulation of the cap dynamics.

## Physical playback

All physical rollouts use actual MuJoCo stepping. The nominal second-foot replay failed while settling into the initial one-front-foot support. Starting from historical edge 22's real last frame (52.02 s), the updated solution and feedforward equivalent PD replay failed at 0.84 s by head-wall contact. Existing inverse-dynamics feedback yielded 0.14 s of both front feet carrying load with rear support lost. The new whole-body QP controller tracks nominal body and joint acceleration, contact forces and contact-point velocity together, constrains floating-base dynamics and friction, and converts torque into a physically bounded position target. At 50 Hz it reached 0.10 s of both front and both rear feet loaded but failed at 1.84 s from RL hip-floor collision. At 250 Hz it failed earlier in two tested configurations. No tested variant reached stable dual support.

The isolated optimized button-press segment was replayed in the modified scratch model with actual 1.0 m spring buttons. Both 40/1 and 65/2.5 PD gains collided with the lower adjacent button at about 1.5 s, without moving the target button. Adding 65 mm nominal sphere-to-adjacent-cap-center clearance did not eliminate this collision. The previously validated configuration-bank press at this height (1.0 m FL, selected candidate 2) remains an independent successful local physical result; its saved trajectory reports one target trigger, no adjacent trigger, peak displacement 3.156 mm and no unexpected contact. It has not been connected to the new physical wall approach.

Key artifacts: [nominal dynamics and replay](second_swing_audit.json), [measured-start dynamics and replay](second_swing_actual_audit.json), [tracking comparison](second_swing_comparison.png), [existing feedback](second_swing_feedback_audit.json), [whole-body feedback](whole_body_feedback.json), [press physical audit](button_press_physics.json), [clearance press physical audit](button_press_clearance_physics.json), [full reference frames](full_kinematic_preview.json).

## Reproduction

AnyMotion source: https://github.com/fan-ziqi/anymotion/tree/5c5a24ddf89998cc13be3d249146c6f9efbb98b3
Project homepage: https://fan-ziqi.github.io/anymotion/

The independent AnyTO package was used from a sparse source checkout with CasADi 3.7.2 installed to a temporary target directory. No installation into the Go2 conda environment was required. Install the independent source and dependency as follows (from the repository root, with the Go2 conda environment activated).

```bash
git clone --filter=blob:none --no-checkout https://github.com/fan-ziqi/anymotion.git /tmp/anymotion_go2_src
git -C /tmp/anymotion_go2_src config core.sparseCheckout true
printf '/anyto/\n' > /tmp/anymotion_go2_src/.git/info/sparse-checkout
git -C /tmp/anymotion_go2_src checkout 5c5a24ddf89998cc13be3d249146c6f9efbb98b3
python -m pip install --no-deps --target /tmp/anymotion_go2_deps casadi==3.7.2
```

The whole-body QP audit also uses OSQP (tested 1.1.3). Set `PYTHONPATH=src:.:/tmp/anymotion_go2_src:/tmp/anymotion_go2_deps`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `ANYTO_JIT=0`. From the repository root, run the scripts in this directory with `/home/yifeiy/miniconda3/envs/go2_unilab/bin/python`. The order is model probe, second-foot solvers, audits, connector, press solver, and rendering. The original bounded-action press result is preserved with the bounded-action suffix and can be reproduced with `solve_button_press.py --bounded-action`. The video is generated using `MUJOCO_GL=egl`.

## Conclusion

AnyTO can import the exact native robot and produce useful physically constrained reference candidates. It is worth using for pretraining/trajectory reference development, contact-transition design and diagnostics. The limiting issue in these experiments is robust tracking and load transfer with the real soft contacts and highly upright robot. In particular, the full reference is currently validated kinematically only. The user-facing video therefore explicitly labels it as prescribed configuration playback. A later physical-validation pass can optimize the actual contact-aware feedback controller or use trajectory optimization/learning with the real plant, with the 1.0 m isolated press data as a successful endpoint example.

## Diagonal gait follow-up

AnyTO was used to solve a stand-to-stand flat gait with six alternating simultaneous diagonal swings (FL + RR and FR + RL), including load-transfer phases. The physical robot model and action/torque bounds are the same as in the initial pilot. A second gait connects resting posture to the near-wall configuration, with both rear landing targets reserved 6 cm behind their final values. The two wall-entry motions then move FL + RR and FR + RL simultaneously, giving both hind feet a real forward transfer while the forefeet move from ground to wall.

| Optimization | Duration | Solver time | Forbidden dense frames |
| --- | ---: | ---: | ---: |
| Flat diagonal gait | 3.14 s | 21.76 s | 0 |
| Paired-wall approach | 3.14 s | 23.40 s | 0 |
| Wall entry FL + RR | 1.61 s | 6.16 s | 0 |
| Wall entry FR + RL | 1.85 s | 7.36 s | 0 |

All four optimizations returned acceptable solutions. The standalone gait moves 0.60 m, has peak reference speed 0.479 m/s, lifts both feet in every swing by approximately 4.6–4.8 cm and has 78.2% peak dense torque utilization. The dense audit still reports a 6.19 N peak cone violation and 0.413 Nm peak free-base moment residual between collocation samples. The independent native PD physical rollout completed, moving 0.528 m in the 3.84 s test (including settling/holding) without collision or fall. Both designated support feet were truly loaded on all 102 swing frames, and both moving feet unloaded on 83/102 (81.4%) using a 2.5 N threshold. The physical near-wall approach failed at 2.66 s, including settling, on RR calf-floor contact. Full wall-entry physical feasibility remains open.

The updated complete reference, with diagonal wall approach **and** two diagonal wall-entry transfers, contains 845 frames, 16.9 s reference duration and zero forbidden contact frames. The other high-brace and press/recovery phases follow the earlier reference. Markers identify the prescribed support/landing targets by leg (FL blue, FR orange, RL green, RR purple). The overlay is intended as reference contact visualization. In the actual flat physics video, current measured normal loads and loaded-foot projections are also displayed.

- [Flat diagonal gait, actual MuJoCo PD replay](flat_diagonal_gait_physics.mp4)
- [Flat diagonal gait, optimized reference](flat_diagonal_gait.mp4)
- [Full standing-to-button diagonal reference](standing_to_button_diagonal.mp4)
- [Dense dynamic and physical audits](diagonal_gait_audit.json)
- [Flat reference contact schedule](diagonal_gait_contacts.json)
- [Paired wall approach schedule](paired_wall_approach_contacts.json)
- [Paired wall entry goals](diagonal_wall_entry_plan.json)

Reproduce with the same AnyTO environment described above: run `solve_diagonal_gait.py`, `plan_diagonal_wall_entry.py`, `solve_diagonal_gait.py --paired-wall`, `solve_diagonal_wall_entry.py 0`, `solve_diagonal_wall_entry.py 1`, `audit_diagonal.py`, and then `render_diagonal.py flat`, `render_diagonal.py flat-physics`, and `render_diagonal.py wall` using EGL for rendering.
