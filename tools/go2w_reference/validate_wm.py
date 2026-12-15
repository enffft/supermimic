"""Compare FP32 eager and compiled H8 updates on captured GPU Replay batches."""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from reference_source import REFERENCE_SHA, aligned_source
from validate_accumulation import check_nonfinite_update, difference, optimizer_state, vector


COSINE_MIN = .9999
RELATIVE_MAX = 2e-4


def compare_gradient(reference, candidate):
    comparison = difference(reference, candidate)
    if comparison["reference_norm"] < 1e-8:
        ok = comparison["max_abs"] <= 1e-8
    else:
        ok = comparison["cosine"] >= COSINE_MIN and comparison["relative_l2"] <= RELATIVE_MAX
    return {**comparison, "passed": ok}


def make_pair(train, initial, field, device):
    from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
    from go2w_supermimic.core.training_acceleration import compile_kernel, fixed_wm_step

    def load():
        model = TerrainWorldModel.from_checkpoint(initial["model"], device)
        optimizer = torch.optim.Adam(model.parameters())
        optimizer.load_state_dict(copy.deepcopy(initial["optimizer"]))
        return model, optimizer

    reference, candidate = load(), load()
    candidate[0]._fixed_wm_step = compile_kernel(fixed_wm_step)
    return reference, candidate


def measure(train, model, optimizer, field, batch, buffers):
    with torch.no_grad():
        for key, buffer in model.named_buffers():
            buffer.copy_(buffers[key])
    captured = {}
    original = model.terrain_loss_parts

    def loss_parts(data, terrain, *args, **kwargs):
        result = original(data, terrain, *args, **kwargs)
        names = ("dynamics_and_contacts_sum", "collision_sum", "contact_sum", "force_sum",
                 "collision_count", "collision_positives", "collision_predictions", "dynamics_count")
        captured["parts"] = dict(zip(names, (float(value.detach()) for value in result)))
        parts = captured["parts"]
        parts["dynamics_sum"] = parts["dynamics_and_contacts_sum"] - .1 * (parts["contact_sum"] + parts["force_sum"])
        return result

    model.terrain_loss_parts = loss_parts
    try:
        loss = model.terrain_loss(batch, field)
    finally:
        del model.terrain_loss_parts
    optimizer.zero_grad(set_to_none=True)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Captured WM loss became non-finite")
    loss.backward()
    named = tuple(model.named_parameters())
    captured["gradient_keys"] = [key for key, param in named if param.grad is not None]
    captured["raw"] = vector(param.grad for _, param in named if param.grad is not None)
    initial = vector(model.parameters())
    if not train.finish_update(optimizer, list(model.parameters())):
        raise RuntimeError("Captured WM gradient became non-finite")
    captured["clipped"] = vector(param.grad for _, param in named if param.grad is not None)
    captured["optimizer"] = optimizer_state(optimizer)
    captured["parameters"] = vector(model.parameters())
    captured["parameter_update"] = captured["parameters"] - initial
    captured["loss"] = float(loss.detach())
    return captured


def replay_sequence(train, pair, field, records):
    results = []
    for name, record in records:
        first, second = (measure(train, model, optimizer, field, record["batch"], record["buffers"])
                         for model, optimizer in pair)
        same_gradient_keys = first["gradient_keys"] == second["gradient_keys"]
        raw = compare_gradient(first["raw"], second["raw"]) if same_gradient_keys else {"passed": False}
        clipped = compare_gradient(first["clipped"], second["clipped"]) if same_gradient_keys else {"passed": False}
        counts_equal = all(first["parts"][key] == second["parts"][key] for key in
                           ("dynamics_count", "collision_count", "collision_positives"))
        losses_close = all(abs(first["parts"][key] - second["parts"][key])
                           <= RELATIVE_MAX * max(1, abs(first["parts"][key])) for key in first["parts"])
        record = {"case": name, "reference_loss": first["loss"], "candidate_loss": second["loss"],
                  "reference_parts": first["parts"], "candidate_parts": second["parts"],
                  "counts_equal": counts_equal, "loss_parts_close": losses_close,
                  "gradient_keys_equal": same_gradient_keys, "gradient_parameters": len(first["gradient_keys"]),
                  "raw_gradient": raw, "clipped_gradient": clipped,
                  "parameter_update": difference(first["parameter_update"], second["parameter_update"]),
                  "parameters": difference(first["parameters"], second["parameters"]),
                  "optimizer_steps_equal": first["optimizer"]["steps"] == second["optimizer"]["steps"]}
        for moment in ("exp_avg", "exp_avg_sq"):
            record[moment] = difference(first["optimizer"][moment], second["optimizer"][moment])
        record["passed"] = (same_gradient_keys and raw["passed"] and clipped["passed"] and counts_equal
                            and losses_close and record["optimizer_steps_equal"])
        results.append(record)
    return results


def terrain_trace(model, field, batch, *, compiled):
    """Observe per-step scan and predictions with the same eager/compiled WM operations."""
    from go2w_supermimic.core.terrain import advance_pose
    from go2w_supermimic.core.training_acceleration import compile_kernel, mask_rows

    def step(model, field, state, pose, context, action, previous):
        features = field.features(state, pose)
        next_state, delta, _, collision = model.forward_all(
            state, action, previous, torch.cat((context, features), -1), pose=pose, field=field,
        )
        return features, next_state, delta, advance_pose(pose, delta), collision

    execute = compile_kernel(step) if compiled else step
    valid = batch["valid"].squeeze(-1).bool().cumprod(1).bool()
    prefix = torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1]), 1)
    state, pose = batch["state"][:, 0], batch["world_pose"][:, 0]
    trace = []
    with torch.no_grad():
        for t in range(valid.shape[1]):
            current = valid[:, t]
            keep = prefix[:, t]
            labels = keep & batch["collision_valid"][:, t, 0].bool() & torch.isfinite(batch["collision"][:, t]).all(-1)
            context, action, previous = batch["context"][:, 0], batch["action"][:, t], batch["previous"][:, t]
            if compiled:
                args = [mask_rows(value, current | labels) for value in (state, pose, context, action, previous)]
                scan, state, delta, pose, collision = execute(model, field, *args)
                trace.append({"scan": scan[current].cpu(), "state": state[current].cpu(), "delta": delta[current].cpu(),
                              "pose": pose[current].cpu(), "collision": collision[labels].cpu()})
            else:
                scan, pred, delta, updated, collision = execute(
                    model, field, state[keep], pose[keep], context[keep], action[keep], previous[keep],
                )
                state, pose = state.clone(), pose.clone()
                state[keep], pose[keep] = pred, updated
                live = current[keep]
                trace.append({"scan": scan[live].cpu(), "state": pred[live].cpu(), "delta": delta[live].cpu(),
                              "pose": updated[live].cpu(), "collision": collision[labels[keep]].cpu()})
    return trace


def validate(args):
    from go2w_supermimic.core import train
    from go2w_supermimic.core.terrain import TerrainField

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with (args.capture / "wm_initial.pt").open("rb") as file:
        initial = torch.load(file, map_location=args.device, weights_only=True)
    field = TerrainField(*initial["field"])
    paths = sorted((args.capture / "wm_batches").glob("batch_*.pt"))
    if len(paths) < 40:
        raise ValueError("Capture at least 40 online WM updates")

    def load(path):
        record = torch.load(path, map_location=args.device, weights_only=True)
        if record["batch"]["state"].shape[:2] != (2048, 8):
            raise ValueError("Expected real WM batches with shape 2048 × 8")
        return record

    pair = make_pair(train, initial, field, args.device)
    updates = replay_sequence(train, pair, field, ((path.name, load(path)) for path in paths))
    print(f"Continuous updates passed {sum(row['passed'] for row in updates)}/{len(updates)}", flush=True)
    exemplar = load(paths[0])
    cases = {"real": exemplar}
    holdout_result = None
    if args.holdout:
        captured = torch.load(args.holdout, map_location=args.device, weights_only=True)["wm"]
        rows = torch.randint(len(captured["state"]), (2048,), generator=torch.Generator().manual_seed(19)).to(args.device)
        cases["contacts_and_collision"] = {**exemplar, "batch": {key: value[rows] for key, value in captured.items()}}
        holdout = cases["contacts_and_collision"]["batch"]
        prefix = holdout["valid"].squeeze(-1).bool().cumprod(1).bool()
        labels = torch.cat((torch.ones_like(prefix[:, :1]), prefix[:, :-1]), 1)
        labels &= holdout["collision_valid"][:, :, 0].bool()
        targets = holdout["next"].transpose(0, 1)[prefix.T].cpu().double()
        rmses = []
        for model, _ in pair:
            steps = terrain_trace(model, field, holdout, compiled=False)
            predictions = torch.cat([step["state"] for step in steps]).double()
            rmses.append(float((predictions - targets).square().mean().sqrt()))
        holdout_result = {
            "source": str(args.holdout), "valid_steps": int(prefix.sum()),
            "positive_collision_labels": int((labels & (holdout["collision"][:, :, 0] > .5)).sum()),
            "state_rmse_after_sequence": dict(zip(("reference", "candidate"), rmses)),
        }
    masks = {key: value.clone() for key, value in cases.get("contacts_and_collision", exemplar)["batch"].items()}
    masks["valid"][::4, 2, 0] = 0
    masks["next_contacts"][::5, 1] = float("nan")
    masks["collision"][::3, 3] = float("nan")
    for key in ("action", "previous", "next", "pose"):
        masks[key][::4, 3:] = float("nan")
    cases["uneven_masks"] = {**exemplar, "batch": masks}
    terminal = {key: value.clone() for key, value in cases.get("contacts_and_collision", exemplar)["batch"].items()}
    terminal["valid"].zero_()
    cases["terminal_collision_only"] = {**exemplar, "batch": terminal}
    cases["all_invalid"] = {**exemplar, "batch": {
        **terminal, "collision_valid": torch.zeros_like(terminal["collision_valid"]),
    }}

    isolated = []
    traces = {}
    for name, record in cases.items():
        isolated.append(replay_sequence(train, make_pair(train, initial, field, args.device), field, [(name, record)])[0])
        print(f"Isolated {name}: {isolated[-1]['passed']}", flush=True)
        if name not in ("all_invalid", "terminal_collision_only"):
            ref, candidate = make_pair(train, initial, field, args.device)
            for model, _ in (ref, candidate):
                for key, buffer in model.named_buffers():
                    buffer.copy_(record["buffers"][key])
            traces[name] = [
                {key: difference(left[key], right[key]) for key in left if left[key].numel()}
                for left, right in zip(terrain_trace(ref[0], field, record["batch"], compiled=False),
                                       terrain_trace(candidate[0], field, record["batch"], compiled=True))
            ]
    nonfinite = check_nonfinite_update(train, args.device)
    result = {"reference_sha": REFERENCE_SHA, "device": args.device, "batch": 2048, "window": 8,
              "thresholds": {"cosine": COSINE_MIN, "relative_l2": RELATIVE_MAX}, "updates": updates,
              "isolated": isolated, "step_predictions": traces, "nonfinite_adam_unchanged": nonfinite,
              "holdout": holdout_result,
              "passed": all(row["passed"] for row in updates + isolated) and all(nonfinite.values())}
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"WM sequence {sum(row['passed'] for row in updates)}/{len(updates)}, "
          f"isolated {sum(row['passed'] for row in isolated)}/{len(isolated)}", flush=True)
    if not result["passed"]:
        raise SystemExit("Full-shape WM equivalence exceeded the existing FP32 tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    with aligned_source(args.reference, accelerated=True) as source:
        sys.path.insert(0, str(source))
        validate(args)


if __name__ == "__main__":
    main()
