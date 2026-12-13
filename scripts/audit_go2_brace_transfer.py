"""Compare Mani outputs on identical observations before and after Loco transfer."""

import json
from pathlib import Path

import torch

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey


@torch.no_grad()
def main():
    logs = Path("logs")
    init = ppo.read_checkpoint(logs / "go2_historical_loco_34000/historical_loco_mani_rsi_init.pt")
    template = Path(init["origin"]["mani_rsi_template"])
    assert ppo.climbing.digest(template) == init["origin"]["template_sha256"]
    payloads = [
        ppo.read_checkpoint(template),
        init,
        ppo.read_checkpoint(logs / "go2_mani_historical_loco_brace_90min/checkpoint_000482.pt"),
        ppo.read_checkpoint(
            logs / "go2_mani_historical_loco_approach60_120min/checkpoint_000658.pt"
        ),
    ]
    states = [p["rsl"]["actor_state_dict"] for p in payloads]
    for k in states[1]:
        if k.startswith(("mani_head.", "log_std_mani")):
            assert torch.equal(states[0][k], states[1][k])
        else:
            assert all(torch.equal(states[1][k], s[k]) for s in states[2:])
    cfg = init["run_config"]
    cfg["seed"] = 2027
    result = {}
    for slope in (15, 60):
        for start in (0, 1, 2):
            torch.manual_seed(2027)
            env = ppo.build_env(
                cfg, num_envs=32, backend="mujoco", reset=start, key=TaskKey(slope, 0.75, 0.0, "FL")
            )
            try:
                actor = ppo.load_policy(env, cfg, init)
                obs = ppo.DualHeadVector(env).get_observations()
                outputs = []
                for state in states:
                    actor.load_state_dict(state, strict=True)
                    outputs.append(env.task.decode_targets(actor(obs)))

                def rms(a, b):
                    return (a - b).square().mean().sqrt().item()

                result[f"{slope}_{start}"] = {
                    "transfer_shift_rad": rms(*outputs[:2]),
                    "previous_target_rmse_rad": [rms(a, env.task.previous_target) for a in outputs],
                }
            finally:
                env.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
