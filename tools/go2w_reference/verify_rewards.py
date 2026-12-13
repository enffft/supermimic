"""Cross-check finite differences using the original MJLab reward manager."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from diagnose import HORIZONS, Diagnostic, Snapshot, scenarios
from evaluate import FixedCommand, configure


def run(args):
    sys.path[:0] = [str(args.reference.resolve()), str(args.reference.resolve() / "scripts")]
    import torch
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from mjlab.envs import ManagerBasedRlEnv
    from native import NativeEnvironment

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    rows = []
    for scenario in scenarios():
        if scenario.name not in ("left", "right", "yaw_left", "yaw_right", "step_2_approach"):
            continue
        control = FixedCommand()
        control.value = scenario.goal
        env = ManagerBasedRlEnv(configure(checkpoint, scenario.terrain, scenario.level, control), device="cpu")
        try:
            env.reset(seed=2026)
            field = TerrainField.from_env(env)
            bridge = TerrainBridge(env, field)
            env._go2w_posture_bridge = bridge
            diag = Diagnostic(NativeEnvironment(env, bridge, False), bridge, field, checkpoint)
            case_rows = experiment(env, bridge, diag, scenario, torch)
            rows.extend(case_rows)
            print(f"{scenario.name}: {len(case_rows)} original reward observations", flush=True)
        finally:
            env.close()
    with args.output.open("x") as output:
        json.dump({"checkpoint": str(args.checkpoint), "backend": "MJLab 1.6.1 CPU reward manager",
                   "epsilon": .03, "rows": rows}, output, indent=2, allow_nan=False)
        output.write("\n")


def experiment(env, bridge, diag, scenario, torch):
    direction = torch.zeros(1, 16)
    for index, value in scenario.direction.items():
        direction[0, index] = value
    setup = []
    with torch.no_grad():
        obs, _ = env.reset(seed=2026)
        for i in range(140):
            x = float(bridge.robot.data.root_link_pos_w[0, 0] - env.scene.env_origins[0, 0])
            reached = i == 28 if scenario.terrain == "flat" else .55 <= x < .81
            if reached:
                break
            action = diag.actor(obs["actor"])
            setup.append(action.clone())
            obs, _, ended, timeout, _ = env.step(bridge.env_action(action))
            if ended or timeout:
                return []
        else:
            return []
        previous = setup[-1] if setup else torch.zeros(1, 16)
        anchor = Snapshot(np.empty(0), bridge.state().clone(), bridge.pose().clone(),
                          obs["actor"].clone(), previous, bridge.context().clone(),
                          direction.new_tensor([scenario.goal]), 0, len(setup))

        def real_branch(sign, duration):
            obs, _ = env.reset(seed=2026)
            for action in setup:
                obs, _, ended, timeout, _ = env.step(bridge.env_action(action))
                if ended or timeout:
                    raise RuntimeError("Nominal prefix terminated during restart")
            torch.testing.assert_close(bridge.state(), anchor.state, rtol=0, atol=1e-7)
            torch.testing.assert_close(bridge.pose(), anchor.pose, rtol=0, atol=1e-7)
            torch.testing.assert_close(obs["actor"], anchor.history, rtol=0, atol=1e-7)
            trace = []
            for i in range(32):
                action = diag.actor(obs["actor"])
                if i < duration:
                    action = action + sign * .03 * direction
                if (action.abs() > 1).any():
                    break
                obs, reward, ended, timeout, _ = env.step(bridge.env_action(action))
                terms = {k: v[0] * env.step_dt
                         for k, v in env.reward_manager.get_active_iterable_terms(0)}
                if abs(sum(terms.values()) - float(reward[0])) > 1e-6:
                    raise RuntimeError("Per-term reward does not sum to the runtime reward")
                trace.append((float(reward[0]), terms))
                if ended or timeout:
                    break
            return trace

        rows = []
        for duration in (1, 8):
            pos, neg = real_branch(1, duration), real_branch(-1, duration)
            for h in HORIZONS:
                if min(len(pos), len(neg)) < h:
                    continue
                _, p_terms, p_values = diag.imagined(anchor, direction, .03, duration, h)
                _, n_terms, n_values = diag.imagined(anchor, direction, -.03, duration, h)
                def physical(trace):
                    return sum(diag.gamma**i * r[0] for i, r in enumerate(trace[:h]))
                physical_terms = {
                    name: sum(diag.gamma**i * (p[1][name] - n[1][name])
                              for i, (p, n) in enumerate(zip(pos[:h], neg[:h], strict=True))) / .06
                    for name in pos[0][1]
                }
                rows.append({"skill": scenario.name, "anchor_step": anchor.anchor_step,
                             "horizon": h, "perturbation_steps": duration,
                             "real_reward_fd": (physical(pos) - physical(neg)) / .06,
                             "real_terms_fd": physical_terms,
                             "wm_reward_fd": float((sum(p_terms.values()) - sum(n_terms.values())) / .06),
                             "wm_terms_fd": {k: float((p_terms[k] - n_terms[k]) / .06) for k in p_terms},
                             "target_bootstrap_fd": float((p_values["target_critic"]
                                                           - n_values["target_critic"]) / .06)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
