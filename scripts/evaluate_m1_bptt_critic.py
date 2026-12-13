#!/usr/bin/env python3
"""Compare M1 Critic calibration on identical held-out physical trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from audit_m1_dual_regression_gradients import starts_for
from audit_m1_dual_regression_wm import context, load_trace
from supermimic.sugarv2.dynamic_dual_head import DualHeadCritic
from supermimic.sugarv2.dynamic_learning import critic_features, value_of
from supermimic.sugarv2.dynamic_train import checkpoint, policy_config


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_run", type=Path)
    parser.add_argument("physical_trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bank, lane, _, _ = context(args.original_run, args.output.with_suffix(".xml"), assist=False)
    try:
        trace = load_trace(args.physical_trace)
        references = list(bank.ids)
        if trace["applied_eq_active"].any() or list(trace["reference_ids"]) != references:
            raise ValueError("Expected unassisted fixed-set traces in reference order")
        samples, starts = starts_for(trace, 16)
        output = {}
        for path in args.checkpoints:
            saved = checkpoint(path, training=True)
            cfg = policy_config(saved["metadata"])
            critic = DualHeadCritic(task_conditioned=cfg.critic.training_mode == "mixed_gae").eval()
            critic.load_state_dict(saved["critic"])
            predictions = value_of(critic, critic_features(critic, bank, *starts)).numpy()
            rows = []
            for index, (phase, step, row) in enumerate(samples):
                terminals = np.flatnonzero(trace["control_done"][step:, row] & trace["tracking_alive"][step:, row])
                if len(terminals):
                    reward = trace["reward"][step:step + terminals[0] + 1, row]
                    actual = float(reward @ (cfg.learning.gamma ** np.arange(len(reward))))
                    rows.append({"phase": phase, "reference": references[row], "frame": int(step),
                                 "target": actual, "prediction": float(predictions[index])})
            estimate = np.array([row["prediction"] for row in rows])
            target = np.array([row["target"] for row in rows])
            output[str(path)] = {"samples": len(rows), "bias": float((estimate - target).mean()),
                                 "rmse": float(np.sqrt(np.mean((estimate - target)**2))),
                                 "rank_correlation": float(spearmanr(estimate, target).statistic), "rows": rows}
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    finally:
        lane.close()


if __name__ == "__main__":
    main()
