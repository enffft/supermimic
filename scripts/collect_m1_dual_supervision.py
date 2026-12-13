#!/usr/bin/env python3
"""Record a shard of real table A rollouts for dual-head supervision."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from supermimic.sugarv2.dynamic_actions import (
    install_limits, motor_coordinates, observation_coordinates, residual_action_definition,
)
from supermimic.sugarv2.dynamic_learning import TrainingConfig
from supermimic.sugarv2.dynamic_priors import FLAG_SUPPORT_SWITCH, VALID_MASK, action_fingerprint
from supermimic.sugarv2.dynamic_reference import GRASP_END, IMPACT, PLACE, TASK, MotionBank, Reference
from supermimic.sugarv2.dynamic_supervision import SUPERVISION_SCHEMA, shared_policy_contract
from supermimic.sugarv2.dynamic_train import checkpoint, from_index, policy_contract
from supermimic.sugarv2.dynamic_unilab import BallCollectionLane
from tools.ball_collection.batch_generate import scene_fingerprint


@torch.no_grad()
def collect(args):
    torch.set_num_threads(1)
    meta = checkpoint(args.checkpoint, metadata_only=True)
    refs = [Reference.load(path) for path in from_index(args.bank)]
    if not refs or len({ref.record["id"] for ref in refs}) != len(refs):
        raise ValueError("Expected a nonempty shard with unique reference IDs")
    cfg = TrainingConfig.from_dict(yaml.safe_load(args.learning_config.read_text()))
    drives = residual_action_definition(meta["action_definition"])
    bank = MotionBank(refs, *observation_coordinates(drives), "cpu", action=cfg.action, task=cfg.task,
                      prior_source="table_a", prior_cache_dir=args.cache,
                      prior_torque_bound_factor=cfg.dynamics_prior.torque_bound_factor)
    generator = torch.Generator().manual_seed(args.seed)
    with TemporaryDirectory(prefix="m1-supervision-") as tmp:
        lane = BallCollectionLane(bank, Path(meta["source_scene"]), Path(tmp) / "scene.xml", len(refs),
                                  args.cpu_ids, *motor_coordinates(drives), generator, evaluation=True)
        try:
            bank.attach_prior_sidecars(lane.model, drives)
            install_limits(lane, drives)
            rows = {name: [] for name in ("condition", "torque", "phase", "weight", "layout", "ball_count")}
            hashes = np.asarray([scene_fingerprint(ref.record["scene"]) for ref in refs])
            examples_by_scene = torch.zeros(len(refs), dtype=torch.long)
            stats = torch.zeros((len(refs), 2), dtype=torch.long)
            for start_mode in ("birth", "rsi"):
                frame = torch.zeros(len(refs), dtype=torch.long)
                if start_mode == "rsi":
                    back = torch.randint(25, 151, (len(refs),), generator=generator)
                    frame = (bank.events[lane.rows, 0, IMPACT] - back).clamp_min(0)
                lane.reset(lane.rows, reference=lane.rows, frame=frame, jitter=False)
                alive = torch.ones(len(refs), dtype=torch.bool)
                zero = (torch.zeros(len(refs), 23), torch.zeros(len(refs), 18))
                for step in range(args.steps):
                    state = lane.state()
                    task = lane.gate[:, TASK]
                    marks = bank.events[lane.reference, task]
                    phase = torch.where(lane.gate[:, PLACE].bool(), 3,
                                        torch.where(lane.frame < marks[:, IMPACT], 0,
                                                    torch.where(lane.frame <= marks[:, GRASP_END], 1, 2)))
                    command_frame = bank.command_frame(lane.reference, lane.frame, lane.gate)
                    index = bank.offset[lane.reference] + command_frame
                    # Keep a denser sample around closure, lift and slips than during approach.
                    valid = alive & (bank.prior_valid[index] == VALID_MASK)
                    valid &= (step % args.stride == 0) | ((phase != 0) & (step % 2 == 0))
                    if valid.any():
                        feat = bank.condition(state[valid], lane.last[valid], lane.reference[valid],
                                              lane.frame[valid], lane.gate[valid])
                        rows["condition"].append(torch.cat(feat, dim=-1).numpy())
                        rows["torque"].append(bank.prior_torque[index[valid]].numpy())
                        rows["phase"].append(phase[valid].numpy())
                        switch = (bank.prior_flags[index[valid]] & FLAG_SUPPORT_SWITCH) != 0
                        rows["weight"].append(torch.where(switch, .5, 1.).numpy())
                        rows["layout"].append(hashes[valid.numpy()])
                        rows["ball_count"].append(bank.ball_count[valid].numpy())
                        examples_by_scene += valid
                    action = bank.execute(zero, lane.reference, lane.frame, gate=lane.gate, state=state)
                    _, _, done, switch, events, _ = lane.step(action)
                    stats[:, 0] += alive & events[1]
                    stats[:, 1] += alive & events[0]
                    alive &= ~(done | switch)
                    if not alive.any():
                        break
                print(json.dumps(dict(start=start_mode, control_steps=step + 1, truncated=int(alive.sum()))), flush=True)
            if not examples_by_scene.all():
                raise ValueError("Each reference requires at least one valid supervised sample")
            prior = shared_policy_contract(policy_contract(cfg))
            identity = dict(schema=SUPERVISION_SCHEMA, action=action_fingerprint(drives), policy=prior,
                            control=bank.prior_identity["control"], torque_bound=bank.execution_spec.torque_bound.tolist())
            with args.output.open("xb") as stream:
                np.savez_compressed(stream, metadata=json.dumps(identity),
                                    **{name: np.concatenate(parts) for name, parts in rows.items()})
            print(json.dumps(dict(references=len(refs), examples=int(examples_by_scene.sum()),
                                  lifts=int(stats[:, 0].sum()), falls=int(stats[:, 1].sum()))), flush=True)
        finally:
            lane.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--bank", required=True, type=Path)
    p.add_argument("--learning-config", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-ids", type=int, nargs="+", default=[min(os.sched_getaffinity(0))])
    args = p.parse_args()
    if min(args.steps, args.stride) < 1 or args.output.exists():
        p.error("Use positive sizes and a new output file")
    collect(args)


if __name__ == "__main__":
    main()
