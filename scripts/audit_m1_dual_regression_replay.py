#!/usr/bin/env python3
"""Run bounded, assisted head substitutions through the production evaluator."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from supermimic.sugarv2 import dynamic_train as trainer
from supermimic.sugarv2.ball_teacher import WHEELS
from supermimic.sugarv2.dynamic_dual_head import DualHeadTeacher
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    RELEASED,
    WAIT,
)
from supermimic.sugarv2.dynamic_unilab import BallCollectionLane
from supermimic.sugarv2.dynamic_wheels import LEG_INDICES

GROUPS = {"legs": LEG_INDICES, "wheels": WHEELS, "arm": tuple(range(16, 22)), "jaw": (22,)}


class MixedTeacher(DualHeadTeacher):
    def __init__(self, nominal, supervised, restore):
        super().__init__()
        self.nominal = nominal
        # Keep the independent Supervisor out of the RL checkpoint's state-dict namespace.
        object.__setattr__(self, "supervised", supervised)
        self.restore = restore

    def forward(self, *condition):
        movement, torque = super().forward(*condition)
        if self.nominal:
            movement = torch.zeros_like(movement)
        if self.restore:
            movement = movement.clone()
            movement[:, GROUPS[self.restore]] = 0
        if self.supervised is not None:
            _, torque = self.supervised(*condition)
        return movement, torque


def recording_lane(cfg, rows):
    class RecordingLane(BallCollectionLane):
        def step(self, action):
            last, gate, clip = self.last.clone(), self.gate.clone(), self.reference.clone()
            ball = self.bank.target(clip, gate)
            eq = self.hold_ids[ball] if self.assist else None
            prev_active = (self.eq_active[self.rows, eq].clone() if self.assist else
                           torch.zeros_like(ball, dtype=torch.bool))
            prev_anchor = self.eq_data[self.rows, eq, :6].clone() if self.assist else self.qpos.new_zeros((len(ball), 6))
            before = self.normal[self.rows, ball].clone()
            result = super().step(action)
            following, frame, _, _, events, hold_2s = result
            reward_gate = gate.clone()
            reward_gate[:, ASSIST_ACTIVE] = self.assist_step[:, 1]
            wait, heading = self.grasp_wait_step, self.basket_wait_step
            stationary = self.bank.stationary(clip, frame, self.gate)
            grasp_stationary = None if wait is None else wait.frozen
            if wait is not None:
                stationary = wait.frozen if heading is None else wait.frozen | heading.frozen
            wheel, interaction, stability = [], [], []
            reward = self.bank.dense_reward(
                following,
                clip,
                frame,
                reward_gate,
                action,
                last,
                events,
                **cfg.reward.dense_kwargs(),
                stationary=stationary,
                grasp_stationary=grasp_stationary,
                released=self.gate[:, RELEASED].bool(),
                wait_count=self.gate[:, WAIT],
                wheel_metrics=wheel,
                interaction_metrics=interaction,
                stability_metrics=stability,
            )
            rows.append(
                {
                    "reward": reward.numpy(),
                    "finger_normal_n": self.normal[self.rows, ball].numpy(),
                    "control_finger_normal_n": before.numpy(),
                    "events": torch.stack(events, -1).numpy(),
                    "holding_2s": hold_2s.numpy(),
                    "next_gate": self.gate.clone().numpy(),
                    "reward_gate": reward_gate.numpy(),
                    "stationary": stationary.numpy(),
                    "grasp_stationary": grasp_stationary.numpy(),
                    "interaction_reward": interaction[0].numpy(),
                    "stability_reward": stability[0][0].T.numpy(),
                    "wheel_reward": wheel[0][0].numpy(),
                    "prior_eq_active": prev_active.numpy(),
                    "prior_eq_anchor": prev_anchor.numpy(),
                    "applied_eq_active": (self.eq_active[self.rows, eq] if self.assist else prev_active).numpy(),
                    "applied_eq_anchor": (self.eq_data[self.rows, eq, :6] if self.assist else prev_anchor).numpy(),
                }
            )
            return result

    return RecordingLane


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("label")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--table", action="store_true")
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--supervised-torque", action="store_true")
    p.add_argument("--restore", choices=GROUPS)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--unassisted", action="store_true")
    p.add_argument("--cpu", type=int, nargs="+", default=[18, 19])
    p.add_argument("--bank", type=Path, action="append")
    args = p.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    output = args.destination / f"{args.label}.json"
    if output.exists():
        raise FileExistsError(output)
    cfg = trainer.policy_config(trainer.checkpoint(args.checkpoint, metadata_only=True))
    sup = None
    if args.supervised_torque:
        sup = DualHeadTeacher().eval()
        sup.load_state_dict(trainer.checkpoint(args.root / "train/wm_030min.pt")["teacher"])
    rows = []
    raw = args.destination / f"{args.label}.npz"
    banks = args.bank or [Path(f"logs/m1_multiball/eval_{n}") for n in range(1, 5)]
    trainer_args = SimpleNamespace(
        checkpoint=args.checkpoint,
        command="evaluate",
        bank=banks,
        assist_hold=not args.unassisted,
        output=output,
        steps=11100,
        cpu_ids=args.cpu,
        prior_source="table_a" if args.table else None,
        trajectory=raw if args.trace else None,
    )
    lane = recording_lane(cfg, rows) if args.trace else BallCollectionLane
    with (
        patch.object(
            trainer, "DualHeadTeacher", lambda: MixedTeacher(args.nominal, sup, args.restore)
        ),
        patch.object(trainer, "BallCollectionLane", lane),
    ):
        trainer.run_policy(trainer_args)
    if args.trace:
        np.savez_compressed(
            raw.with_name(f"{raw.stem}.reward.npz"),
            **{key: np.stack([row[key] for row in rows]) for key in rows[0]},
        )


if __name__ == "__main__":
    main()
