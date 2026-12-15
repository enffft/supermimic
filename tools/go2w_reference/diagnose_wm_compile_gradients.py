"""Replay one captured 2048x8 WM batch through eager and compiled BPTT."""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

from reference_source import aligned_source


def check(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    initial = torch.load(args.capture / "wm_initial.pt", map_location=device, weights_only=True)
    record = torch.load(args.batch, map_location=device, weights_only=True)
    if record["batch"]["state"].shape[:2] != (2048, 8):
        raise ValueError("Expected the original 2048 environment, 8-step captured Replay batch")

    with aligned_source(args.reference, accelerated=True,
                        optimization_config=args.optimization_config) as source:
        sys.path.insert(0, str(source))
        from go2w_supermimic.core.terrain import TerrainField
        from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
        from go2w_supermimic.core.training_acceleration import compile_kernel, fixed_wm_step
        from go2w_supermimic.core import train

        field = TerrainField(*initial["field"])

        def replay(mode):
            model = TerrainWorldModel.from_checkpoint(initial["model"], device)
            with torch.no_grad():
                for name, value in model.named_buffers():
                    value.copy_(record["buffers"][name])
            if mode == "compiled_wm":
                model._fixed_wm_step = compile_kernel(fixed_wm_step)
            batch = {name: value.detach().clone() for name, value in record["batch"].items()}
            batch["state"].requires_grad_(True)
            batch["world_pose"].requires_grad_(True)
            optimizer = torch.optim.Adam(model.parameters())
            optimizer.load_state_dict(copy.deepcopy(initial["optimizer"]))
            optimizer.zero_grad(set_to_none=True)
            loss = model.terrain_loss(batch, field)
            loss.backward()
            torch.cuda.synchronize(device)
            parameter_gradients = [p.grad for p in model.parameters() if p.grad is not None]
            state_gradient = batch["state"].grad
            pose_gradient = batch["world_pose"].grad
            result = {
                "loss": float(loss.detach()),
                "loss_finite": bool(torch.isfinite(loss)),
                "gradient_parameter_tensors": len(parameter_gradients),
                "nonfinite_parameter_tensors": sum(not bool(torch.isfinite(g).all())
                                                    for g in parameter_gradients),
                "finite_parameter_gradient_norm": float(torch.linalg.vector_norm(torch.cat([
                    g.detach().flatten() for g in parameter_gradients if torch.isfinite(g).all()
                ]))),
                "state_gradient_nonfinite_values": int((~torch.isfinite(state_gradient)).sum()),
                "pose_gradient_nonfinite_values": int((~torch.isfinite(pose_gradient)).sum()),
                "state_gradient_nonfinite_rows": int((~torch.isfinite(state_gradient).all(dim=(-1, -2))).sum()),
                "pose_gradient_nonfinite_rows": int((~torch.isfinite(pose_gradient).all(dim=(-1, -2))).sum()),
                "state_gradient_norm": float(torch.linalg.vector_norm(
                    state_gradient[torch.isfinite(state_gradient)])),
                "pose_gradient_norm": float(torch.linalg.vector_norm(
                    pose_gradient[torch.isfinite(pose_gradient)])),
            }
            result["all_gradients_finite"] = (
                result["nonfinite_parameter_tensors"] == 0
                and result["state_gradient_nonfinite_values"] == 0
                and result["pose_gradient_nonfinite_values"] == 0
            )
            if mode == "eager":
                before = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
                updated = train.finish_update(optimizer, list(model.parameters()))
                after = torch.cat([p.detach().flatten() for p in model.parameters()])
                result["optimizer_update_accepted"] = bool(updated)
                result["parameter_delta_norm"] = float(torch.linalg.vector_norm(after - before))
                result["optimizer_steps"] = max(int(state.get("step", 0))
                                                 for state in optimizer.state.values())
            return result

        eager = replay("eager")
        compiled = replay("compiled_wm")
        output = {
            "batch": {"size": 2048, "window": 8, "source": str(args.batch)},
            "reference_sha": "9d15569a8e7d688eda27b3ed2ae14315ea90bbd2",
            "eager": eager,
            "compiled_wm": compiled,
            "loss_abs_difference": abs(eager["loss"] - compiled["loss"]),
            "compiled_failure_reproduced": not compiled["all_gradients_finite"],
            "eager_fallback_passed": eager["all_gradients_finite"]
            and eager["optimizer_update_accepted"] and eager["parameter_delta_norm"] > 0,
        }
        output["passed"] = output["compiled_failure_reproduced"] and output["eager_fallback_passed"]
        with args.output.open("x") as file:
            json.dump(output, file, indent=2, allow_nan=False)
            file.write("\n")
        print(json.dumps(output, indent=2, allow_nan=False), flush=True)
        if not output["passed"]:
            raise SystemExit("Expected compiled-gradient failure/eager-update behavior was not reproduced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--optimization-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    check(args)


if __name__ == "__main__":
    main()
