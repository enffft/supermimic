"""Train the M1 torque head from actual table A rollouts."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.dynamic_dual_head import DUAL_CHECKPOINT_SCHEMA, DUAL_FEATURES, DualHeadTeacher
from supermimic.sugarv2.dynamic_execution import STANDING_RESIDUAL_TORQUE, ZERO_CENTERED_TORQUE, learned_torque
from supermimic.sugarv2.dynamic_priors import (
    FLAG_SUPPORT_SWITCH,
    VALID_MASK,
    action_fingerprint,
    _json_hash,
)
from supermimic.sugarv2.dynamic_reference import GRASP_END, IMPACT, PLACE
from supermimic.sugarv2.interaction_train import save_checkpoint

SUPERVISION_SCHEMA = f"{DUAL_CHECKPOINT_SCHEMA}_supervised"
CONDITION_WIDTHS = (93, 4, 3, 252, 46)


def shared_policy_contract(contract):
    result = deepcopy(contract)
    result["dynamics_prior"].pop("source")
    result["dynamics_prior"].pop("torque_parameterization", None)
    return result


def save_examples(path, trace, condition, refs, layouts, action, control, contract, torque_bound):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    usable = trace["tracking_alive"] & (trace["prior_valid_bits"] == VALID_MASK)
    frames = trace["control_frame"]
    events = trace["tracking_events"]
    place = trace["control_gate"][..., PLACE].astype(bool)
    phase = np.where(place, 3, np.where(frames < events[..., IMPACT], 0,
                                       np.where(frames <= events[..., GRASP_END], 1, 2)))
    row = np.nonzero(usable)[1]
    if not len(row):
        raise ValueError("No valid supervision examples in the rollout")
    metadata = dict(schema=SUPERVISION_SCHEMA, action=action_fingerprint(action), control=control,
                    policy=shared_policy_contract(contract), torque_bound=torque_bound.tolist())
    with path.open("xb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), condition=condition[usable],
                            torque=trace["torque_pre"][usable], phase=phase[usable],
                            weight=np.where(trace["prior_flags"][usable] & FLAG_SUPPORT_SWITCH, .5, 1.),
                            layout=np.asarray(layouts)[row], ball_count=np.asarray([len(ref.order) for ref in refs])[row])


def load_supervised(path, actor, action, contract):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("schema") != SUPERVISION_SCHEMA:
        raise ValueError("Expected an M1 supervised dual-head artifact")
    meta = artifact["metadata"]
    if meta["action"] != action_fingerprint(action) or meta["policy"] != shared_policy_contract(contract):
        raise ValueError("Supervision action coordinates or policy contract differ")
    requested = contract["dynamics_prior"].get("torque_parameterization", ZERO_CENTERED_TORQUE)
    calibration = meta.get("torque_calibration")
    parameterization = calibration["version"] if calibration else ZERO_CENTERED_TORQUE
    if requested != parameterization:
        raise ValueError("Supervised artifact uses a different torque parameterization")
    scale = artifact["torque_scale"]
    if not isinstance(scale, torch.Tensor) or scale.shape != (18,) or not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Invalid supervised torque scales")
    actor.load_state_dict(artifact["actor"])
    return {**meta, "torque_scale": scale.tolist()}


def load_examples(paths):
    metadata = None
    columns = {key: [] for key in ("condition", "torque", "phase", "weight", "layout", "ball_count")}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            current = json.loads(str(archive["metadata"]))
            if current.get("schema") != SUPERVISION_SCHEMA or (metadata is not None and current != metadata):
                raise ValueError(f"{path}: incompatible supervision metadata")
            metadata = current
            for key in columns:
                columns[key].append(archive[key])
    rows = {key: np.concatenate(values) for key, values in columns.items()}
    size = len(rows["condition"])
    if (rows["condition"].shape != (size, DUAL_FEATURES) or rows["torque"].shape != (size, 18)
            or not all(np.isfinite(rows[key]).all() for key in ("condition", "torque", "weight"))
            or any(rows[key].shape != (size,) for key in ("phase", "weight", "layout", "ball_count"))):
        raise ValueError("Invalid supervision arrays")
    return metadata, rows


def split_layouts(layout, ball_count, seed):
    groups, indices = np.unique(layout, return_index=True)
    if len(groups) < 2:
        raise ValueError("Supervision requires at least two layout groups")
    rng = np.random.default_rng(seed)
    validation = []
    for count in np.unique(ball_count):
        pool = rng.permutation(groups[ball_count[indices] == count])
        if len(pool) >= 2:
            validation.extend(pool[:max(1, round(len(pool) * .1))])
    if not validation:
        validation = rng.choice(groups, 1).tolist()
    return np.isin(layout, validation), sorted(map(str, validation))


def fit_supervision(args):
    meta, rows = load_examples(args.examples)
    held_out, validation_layouts = split_layouts(rows["layout"], rows["ball_count"], args.split_seed)
    fit = ~held_out
    training_layouts = sorted(set(rows["layout"][fit].tolist()))
    meta.update(training_layouts=training_layouts, validation_layouts=validation_layouts,
                split_sha256=_json_hash(dict(train=training_layouts, validation=validation_layouts)))
    torch.manual_seed(args.split_seed)
    device = torch.device(args.device)
    condition = torch.tensor(rows["condition"], dtype=torch.float32, device=device)
    target = torch.tensor(rows["torque"], dtype=torch.float32, device=device)
    weight = torch.tensor(rows["weight"], dtype=torch.float32, device=device)
    scale = np.maximum(np.quantile(np.abs(rows["torque"][fit]), .95, axis=0), [2.] * 12 + [.1] * 6)
    scale = torch.tensor(scale, dtype=torch.float32, device=device)
    bound = target.new_tensor(meta["torque_bound"])
    if bound.shape != (18,) or not (torch.isfinite(bound) & (bound > 0)).all():
        raise ValueError("Invalid torque bounds")
    calibration = None
    center = residual_scale = None
    if args.torque_calibration:
        calibration = json.loads(args.torque_calibration.read_text())["calibration"]
        if (calibration.get("version") != STANDING_RESIDUAL_TORQUE or calibration.get("control") != meta["control"]
                or not torch.allclose(bound, target.new_tensor(calibration["torque_bound"]), rtol=1e-6, atol=1e-6)):
            raise ValueError("Standing torque calibration differs from supervision control")
        center = target.new_tensor(calibration["torque_default"])
        residual_scale = target.new_tensor(calibration["torque_residual_scale"])
        if (center.shape != bound.shape or residual_scale.shape != bound.shape
                or not (torch.isfinite(center) & torch.isfinite(residual_scale)
                        & (center.abs() <= bound) & (residual_scale > 0)).all()):
            raise ValueError("Invalid standing torque calibration")
        meta["torque_calibration"] = calibration
    actor = DualHeadTeacher(standing_residual=calibration is not None).to(device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(args.split_seed)
    bins = [[np.flatnonzero(fit & (rows["phase"] == phase) & (rows["ball_count"] == n))
             for n in np.unique(rows["ball_count"])] for phase in range(4)]
    bins = [[bucket for bucket in phase if len(bucket)] for phase in bins]
    bins = [phase for phase in bins if phase]

    def losses(index):
        action, torque = actor(*condition[index].split(CONDITION_WIDTHS, dim=-1))
        move = action.tanh().square()
        move_loss = torch.stack([move[:, indices].mean() for indices in
                                 ([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], [3, 7, 11, 15],
                                  slice(16, 22), slice(22, 23))]).mean()
        predicted = learned_torque(torque, bound, center, residual_scale)
        scaled = ((predicted - target[index]) / scale).square()
        weighted = (scaled * weight[index, None]).mean(0)
        return move_loss, (weighted[:12].mean() + weighted[12:].mean()) * .5

    best, stale = float("inf"), 0
    print(json.dumps(dict(training_examples=int(fit.sum()), validation_examples=int(held_out.sum()),
                          training_layouts=len(training_layouts), validation_layouts=len(validation_layouts))),
          flush=True)
    validation = np.flatnonzero(held_out)
    for epoch in range(args.epochs):
        actor.train()
        train_totals = torch.zeros(2, device=device)
        batches = max(1, (int(fit.sum()) + args.batch_size - 1) // args.batch_size)
        for _ in range(batches):
            phase_batches = []
            for phase in bins:
                for bucket in phase:
                    count = max(1, args.batch_size // (len(bins) * len(phase)))
                    phase_batches.append(rng.choice(bucket, count, replace=True))
            index = torch.as_tensor(np.concatenate(phase_batches), device=device)
            optimizer.zero_grad(set_to_none=True)
            terms = torch.stack(losses(index))
            train_totals += terms.detach()
            terms.sum().backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        actor.eval()
        with torch.no_grad():
            sums = torch.zeros(2, device=device)
            for rows_in_batch in np.array_split(validation, max(1, (len(validation) + args.batch_size - 1) // args.batch_size)):
                index = torch.as_tensor(rows_in_batch, device=device)
                sums += torch.stack(losses(index)) * len(index)
            move_loss, torque_loss = (sums / len(validation)).tolist()
        score = move_loss + torque_loss
        train_move, train_torque = (train_totals / batches).tolist()
        metrics = dict(epoch=epoch + 1, train_action_loss=train_move, train_torque_loss=train_torque,
                       validation_action_loss=move_loss, validation_torque_loss=torque_loss)
        print(json.dumps(metrics), flush=True)
        if score < best:
            best, stale = score, 0
            save_checkpoint(args.output, schema=SUPERVISION_SCHEMA, metadata=meta, actor=actor.state_dict(),
                            torque_scale=scale.cpu(), metrics=metrics)
        else:
            stale += 1
            if stale >= args.patience:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--torque-calibration", type=Path)
    parser.add_argument("--split-seed", type=int, default=20261212)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.patience) <= 0 or args.output.exists():
        parser.error("Use positive training sizes and a new output file")
    fit_supervision(args)


if __name__ == "__main__":
    main()
