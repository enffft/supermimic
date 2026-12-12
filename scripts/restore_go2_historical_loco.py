"""Export a Dual-Head Mani RSI initialization with the historical Go2 Loco branch."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from tensordict import TensorDict

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.terrain_training import restore_actor
from supermimic.push_elevator.teacher import locomotion_targets
from supermimic.push_elevator.unilab.model import SPEC

SOURCE_SHA256 = "0b3d8e4bb26173d13a6ce0b99d5eecf43005927a8ab2e01947c4d0311009487a"


@torch.no_grad()
def equivalence(source, actor, task):
    rng = torch.Generator().manual_seed(20261103)
    history = torch.randn(64, 210, generator=rng)
    velocity = torch.randn(64, 3, generator=rng)
    command = torch.nn.functional.pad(velocity, (0, 9))
    obs = TensorDict(
        {
            "proprio": history,
            "task": command,
            "teacher": torch.randn(64, 7, generator=rng),
            "front_regions": torch.randn(64, 6, generator=rng),
            "mani_geometry": torch.randn(64, actor.mani_geometry_dim, generator=rng),
            "active_head": torch.zeros(64, 1, dtype=torch.bool),
        },
        batch_size=[64],
    )
    # Recreate just the original 213D latent computation from the validated
    # 222D weights whose final nine columns are zero.
    net = source.decoder.mlp.net
    scaled = torch.cat(
        (history * source.decoder.scale, velocity * source.decoder.goal_scale[:3]), -1
    )
    feature = torch.nn.functional.silu(
        torch.nn.functional.linear(scaled, net[0].weight[:, :213].contiguous(), net[0].bias)
    )
    feature = net[2:6](feature)
    old = net[6:](feature).tanh()
    expanded = source(history, command)
    latent, mapped = actor.features(obs), actor(obs)
    mapped_target = locomotion_targets(mapped, task.velocity_params)
    old_target = task.default + 0.25 * old
    for actual, expected in ((feature, latent), (old, mapped), (expanded, mapped)):
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=0)
    torch.testing.assert_close(mapped_target, old_target, atol=2e-6, rtol=0)
    return {
        "latent_max_abs": float((feature - latent).abs().max()),
        "action_213d_max_abs": float((old - mapped).abs().max()),
        "action_222d_max_abs": float((expanded - mapped).abs().max()),
        "q_des_max_abs_rad": float((old_target - mapped_target).abs().max()),
    }


def restore(source, template, output):
    if ppo.climbing.digest(source) != SOURCE_SHA256:
        raise ValueError("Expected the historical Go2 Update 34000 SHA256")
    original, origin, _ = restore_actor(source, "cpu", SPEC.joint_names, legacy=True)
    payload = ppo.read_checkpoint(template)
    cfg = deepcopy(payload["run_config"])
    if ppo.task_class(cfg) is not ppo.ManiRSITask:
        raise ValueError("Expected a Mani RSI template checkpoint")
    cfg["historical_loco"] = True
    env = ppo.build_env(cfg, backend="mujoco", num_envs=1, command=(0, 0, 0))
    try:
        task = env.task
        vector = ppo.DualHeadVector(env)
        observed = vector.get_observations()
        actor = ppo.DualHeadActor(
            observed, ppo.model_groups(task), "actor", 12, **ppo.actor_options(task, cfg)
        )
        actor.load_state_dict(payload["rsl"]["actor_state_dict"], strict=True)
        actor.inherit_historical_loco(original)
        verification = equivalence(original, actor.eval(), task)
        # The template's Mani head, critic and separate PPO std parameters are
        # retained for compatibility. They were learned with its previous latent.
        contract = deepcopy(payload["contract"])
        contract["actor"] = ppo.policy_contract(task)
        provenance = {
            "historical_actor": origin,
            "historical_update": 34000,
            "mani_rsi_template": str(template),
            "template_sha256": ppo.climbing.digest(template),
            "template_update": payload["update"],
            "equivalence": verification,
        }
        result = {
            "schema": ppo.SCHEMA,
            "init_only": True,
            "update": 0,
            "elapsed": 0.0,
            "contract": contract,
            "run_config": cfg,
            "origin": provenance,
            "rsl": {
                "actor_state_dict": actor.state_dict(),
                "critic_state_dict": payload["rsl"]["critic_state_dict"],
            },
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as file:
            torch.save(result, file)
        print(provenance)
    finally:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--template", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    restore(args.source, args.template, args.output)
