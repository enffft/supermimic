"""Launch the flat pure-reference Go2W SuperMimic training profile.

The command intentionally has no training side effects until it is invoked.
Reference states are used for rewards and reset selection only. The Actor gets
the ordinary proprioceptive history, command, and estimator features supplied
by the selected task owner.
"""

import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unisupermimic.rl.algos.supermimic.learner import SuperMimicConfig, SuperMimicLearner
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.env import make_go2w_env
from unisupermimic.tasks.velocity.go2w.motion_prior import MotionBank, ReferenceCollection

ROOT = Path(__file__).resolve().parents[1]


class ReferenceTrackingStage:
    name = "reference_tracking"

    def state_dict(self):
        return {"name": self.name}

    def restore(self, state):
        if state.get("name") != self.name:
            raise ValueError("Checkpoint was created by a different training stage")


def owner_config():
    with initialize_config_dir(
        config_dir=str(ROOT / "src/unisupermimic/conf/supermimic"), version_base="1.3"
    ):
        return compose("config", overrides=["task=go2w_velocity/reference_tracking"])


def build_config(owner, args):
    raw = OmegaConf.to_container(owner.algo, resolve=True)
    names = {field.name for field in fields(SuperMimicConfig)}
    values = {key: value for key, value in raw.items() if key in names}
    values.update(
        iterations=args.iterations,
        init_wm_from=args.wm_warmstart or None,
        init_actor_from=args.actor_warmstart or None,
    )
    return SuperMimicConfig(**values)


def run(args):
    owner = owner_config()
    cfg = build_config(owner, args)
    if args.wm_warmstart and args.actor_warmstart:
        raise ValueError("Choose at most one warm-start source")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    env = make_go2w_env(load_config("reference_tracking"), args.envs)
    bank_cfg = OmegaConf.to_container(owner.motion_bank, resolve=True)
    bank_path = ROOT / bank_cfg["path"]
    bank = MotionBank(bank_path, env.device, {**bank_cfg, "horizon": cfg.horizon,
                                               "qualified_weight": 1.0,
                                               "dynamic_candidate_weight": 0.5,
                                               "phase_samples": 48,
                                               "feature_scales": [0.25, 3.0, 5.0],
                                               "matching_weights": [1.0, 0.25, 0.25],
                                               "command_scale": [0.75, 0.35, 0.80],
                                               "max_command_distance": 0.28})
    term = env.command_manager.get_term("velocity")
    term.mdp.configure_reference_bank(bank)
    collection_cfg = OmegaConf.to_container(owner.env.commands.velocity, resolve=True)
    collection_cfg.update(mode="reference_tracking", rsi_fraction=term.cfg.rsi_fraction)
    collection = ReferenceCollection(bank, env, collection_cfg, stage=ReferenceTrackingStage())
    env.reference_collection = collection
    term.reference_collection = collection
    env.reset()
    learner = SuperMimicLearner(env, cfg, args.output, device=env.device, backend="mujoco")
    learner.extra_state["reference_tracking"] = {
        "mode": "reference_tracking",
        "bank": str(bank_path),
        "bank_identity": bank.identity,
        "initialization": "wm_warmstart" if args.wm_warmstart else "actor_warmstart" if args.actor_warmstart else "scratch",
        "rsi_fraction": 0.40,
    }
    (args.output / "reference_tracking_config.json").write_text(
        json.dumps({"learner": asdict(cfg), "bank": str(bank_path), "bank_identity": bank.identity}, indent=2) + "\n"
    )
    if args.dry_run:
        return
    learner.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=45000)
    parser.add_argument("--wm-warmstart", type=Path)
    parser.add_argument("--actor-warmstart", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
