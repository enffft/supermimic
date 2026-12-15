"""Numerically compare fixed-shape WM and independently compiled learner kernels."""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from reference_source import aligned_source


def flatten(values):
    return torch.cat([value.detach().float().reshape(-1).cpu() for value in values])


def compare(reference, candidate):
    left, right = reference.double().reshape(-1), candidate.double().reshape(-1)
    delta = right - left
    cosine = (1.0 if left.norm().item() < 1e-30 and right.norm().item() < 1e-30
              else torch.nn.functional.cosine_similarity(left, right, dim=0, eps=1e-30).item())
    return {
        "relative_l2": (delta.norm() / left.norm().clamp_min(1e-30)).item(),
        "max_abs": delta.abs().max().item() if delta.numel() else 0.0,
        "cosine": cosine,
    }


def wm_batch_case(source, field, name):
    batch = {key: value.detach().clone() for key, value in source.items()}
    if name == "all_valid":
        rows = source["valid"].squeeze(-1).bool().all(1).nonzero(as_tuple=True)[0]
        batch = {key: value[rows.repeat((len(value) + len(rows) - 1) // len(rows))[:len(value)]]
                 for key, value in source.items()}
    elif name == "atlas_edges":
        batch["world_pose"][0::64, 0, :2] = field.h.new_tensor(field.origin)
        batch["world_pose"][1::64, 0, :2] = field.h.new_tensor((
            field.origin[0] + (field.h.shape[1] - 1) * field.res,
            field.origin[1] + (field.h.shape[0] - 1) * field.res,
        ))
    elif name == "partial_terminal_and_first_collision":
        batch["valid"][::4, 4:, 0] = 0
        batch["collision_valid"].zero_()
        batch["collision_valid"][::4, 4, 0] = 1
        batch["collision"][::4, 4] = 0
        batch["collision"][::4, 4, 1] = 1
        for key in ("action", "previous", "next", "pose", "next_contacts", "collision"):
            batch[key][::4, 5:] = float("nan")
    elif name == "first_severe_collision_only":
        batch["valid"].zero_()
        batch["collision_valid"].zero_()
        batch["collision"][0, 0] = torch.tensor((1., 1.), dtype=batch["collision"].dtype)
        batch["collision_valid"][0, 0, 0] = 1
    elif name == "fully_invalid":
        batch["valid"].zero_()
        batch["collision_valid"].zero_()
    elif name != "captured_fault_batch":
        raise ValueError(name)
    return batch


def run_wm(train, args, field, checkpoint_path, env_order, dt, batch, mode):
    args.wm_execution = mode
    args.compile_learning = "imagination"
    args.compile_imagination = False
    learner = train.Learner(args, field)
    learner.load(str(checkpoint_path), env_order, dt)
    model, optimizer = learner.model, learner.optimizers[0]
    work = {key: value.detach().clone() for key, value in batch.items()}
    work["state"].requires_grad_(True)
    work["world_pose"].requires_grad_(True)
    parameters_before = flatten(list(model.parameters()))
    loss_values = []
    finite = True
    parameter_nonfinite = state_nonfinite = pose_nonfinite = 0
    parameter_grads = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        work["state"].grad = None
        work["world_pose"].grad = None
        loss = model.terrain_loss(work, field)
        loss.backward()
        loss_values.append(float(loss.detach().cpu()))
        parameter_grads = [p.grad if p.grad is not None else torch.zeros_like(p)
                           for p in model.parameters()]
        parameter_nonfinite = sum(int((~torch.isfinite(value)).sum().item()) for value in parameter_grads)
        state_grad = (work["state"].grad if work["state"].grad is not None
                      else torch.zeros_like(work["state"]))
        pose_grad = (work["world_pose"].grad if work["world_pose"].grad is not None
                     else torch.zeros_like(work["world_pose"]))
        state_nonfinite = int((~torch.isfinite(state_grad)).sum().item())
        pose_nonfinite = int((~torch.isfinite(pose_grad)).sum().item())
        finite = bool(torch.isfinite(loss).item()) and not (parameter_nonfinite + state_nonfinite + pose_nonfinite)
        if not finite:
            break
        if not train.finish_update(optimizer, list(model.parameters())):
            raise RuntimeError("WM update was rejected by the normal gradient safety check")
    parameters_after = flatten(list(model.parameters()))
    result = {
        "losses": loss_values,
        "contact_metrics": {key: float(value.detach().cpu())
                            for key, value in model.last_contact_metrics.items()},
        "parameter_gradient": flatten(parameter_grads),
        "state_gradient": state_grad.detach().float().cpu().reshape(-1),
        "pose_gradient": pose_grad.detach().float().cpu().reshape(-1),
        "optimizer_delta": parameters_after - parameters_before,
        "all_gradients_finite": finite,
        "parameter_nonfinite_count": parameter_nonfinite,
        "state_nonfinite_count": state_nonfinite,
        "pose_nonfinite_count": pose_nonfinite,
        "finite": finite,
        "fixed_shape_requested": getattr(model, "_fixed_wm_step", None) is not None,
        "fixed_shape_selected": (getattr(model, "_fixed_wm_step", None) is not None
                                 and bool(batch["valid"].squeeze(-1).bool().cumprod(1).bool().any().item())),
    }
    print(f"  {mode} finite={finite} loss={result['losses']} "
          f"grad_nonfinite=({parameter_nonfinite},{state_nonfinite},{pose_nonfinite})", flush=True)
    del learner, model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def validate_wm(train, args, field, checkpoint_path, order, dt, batch, mode):
    result = {}
    cases = ("captured_fault_batch", "all_valid", "atlas_edges", "partial_terminal_and_first_collision",
             "first_severe_collision_only", "fully_invalid")
    for name in cases:
        print(f"WM equivalence case={name}", flush=True)
        fixture = wm_batch_case(batch, field, name)
        dynamic = run_wm(train, args, field, checkpoint_path, order, dt, fixture, "dynamic_eager")
        fixed = run_wm(train, args, field, checkpoint_path, order, dt, fixture, mode)
        comparison = {
            "loss_abs": max(abs(a - b) for a, b in zip(dynamic["losses"], fixed["losses"])),
            "parameter_gradient": (compare(dynamic["parameter_gradient"], fixed["parameter_gradient"])
                                   if dynamic["finite"] and fixed["finite"] else None),
            "state_gradient": (compare(dynamic["state_gradient"], fixed["state_gradient"])
                               if dynamic["finite"] and fixed["finite"] else None),
            "pose_gradient": (compare(dynamic["pose_gradient"], fixed["pose_gradient"])
                              if dynamic["finite"] and fixed["finite"] else None),
            "optimizer_delta": (compare(dynamic["optimizer_delta"], fixed["optimizer_delta"])
                                if dynamic["finite"] and fixed["finite"] else None),
            "dynamic_contact_metrics": dynamic["contact_metrics"],
            "fixed_contact_metrics": fixed["contact_metrics"],
            "fixed_shape_requested": fixed["fixed_shape_requested"],
            "fixed_shape_selected": fixed["fixed_shape_selected"],
            "expected_fixed_shape_selected": bool(
                fixture["valid"].squeeze(-1).bool().cumprod(1).bool().any().item()),
            "dynamic_finite": dynamic["finite"], "fixed_finite": fixed["finite"],
        }
        metric_error = max((abs(dynamic["contact_metrics"][key] - fixed["contact_metrics"][key])
                            for key in set(dynamic["contact_metrics"]) & set(fixed["contact_metrics"])),
                           default=0.0)
        comparison["contact_metric_max_abs"] = metric_error
        comparison["passed"] = (
            dynamic["finite"] and fixed["finite"]
            and
            comparison["loss_abs"] <= 2e-4
            and comparison["parameter_gradient"]["relative_l2"] <= 2e-3
            and comparison["parameter_gradient"]["cosine"] >= .9999
            and comparison["state_gradient"]["relative_l2"] <= 2e-3
            and comparison["pose_gradient"]["relative_l2"] <= 2e-3
            and comparison["optimizer_delta"]["relative_l2"] <= 2e-3
            and metric_error <= 2e-5
            and fixed["fixed_shape_selected"] == comparison["expected_fixed_shape_selected"]
        )
        result[name] = comparison
    return result


def run_critic(critic, optimizer_state, inputs, targets, indices, function):
    model = copy.deepcopy(critic)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    optimizer.zero_grad(set_to_none=True)
    loss = function(model, inputs, targets, indices)
    loss.backward()
    grads = flatten([p.grad if p.grad is not None else torch.zeros_like(p)
                     for p in model.parameters()])
    if not torch.isfinite(loss) or not torch.isfinite(grads).all():
        raise RuntimeError("Non-finite Critic loss or gradient")
    before = flatten(list(model.parameters()))
    torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1., error_if_nonfinite=True)
    optimizer.step()
    delta = flatten(list(model.parameters())) - before
    return {"loss": float(loss.detach().cpu()), "gradient": grads, "optimizer_delta": delta}


def validate_compiled_kernels(train, acceleration, imagine, learner, fixture, device):
    torch.manual_seed(2026)
    seed = fixture["seed"]
    rows = torch.arange(4096, device=device) % len(seed["state"])
    state = seed["state"][rows]
    pose = seed["world_pose"][rows]
    command = seed["command"][rows]
    context = seed["context"][rows]
    previous = seed["previous"][rows]
    motion_error = seed.get("motion_error", torch.zeros(len(seed["state"]), 3, device=device))[rows]
    critic_input = learner.critic_input(state, command, context, previous, pose, motion_error).detach()
    targets = torch.randn(4096, device=device)
    indices = torch.randperm(4096, device=device)[:2048]
    optimizer_state = learner.optimizers[2].state_dict()
    eager = run_critic(learner.critic, optimizer_state, critic_input, targets, indices,
                       acceleration.critic_loss)
    compiled_fn = acceleration.compile_kernel(acceleration.critic_loss)
    compiled = run_critic(learner.critic, optimizer_state, critic_input, targets, indices, compiled_fn)
    critic_report = {
        "loss_abs": abs(eager["loss"] - compiled["loss"]),
        "gradient": compare(eager["gradient"], compiled["gradient"]),
        "optimizer_delta": compare(eager["optimizer_delta"], compiled["optimizer_delta"]),
    }
    critic_report["passed"] = (
        critic_report["loss_abs"] <= 1e-6
        and critic_report["gradient"]["relative_l2"] <= 1e-5
        and critic_report["optimizer_delta"]["relative_l2"] <= 2e-4
    )

    eager_returns = imagine.lambda_returns
    compiled_returns = acceleration.compile_kernel(eager_returns)
    returns_reports = {}
    for scenario in ("continuous", "early_termination", "graded_collision_survival"):
        torch.manual_seed(2026)
        reward = torch.randn(32, 1024, device=device, requires_grad=True)
        continuation = torch.full((32, 1024), .97, device=device)
        if scenario == "early_termination":
            continuation[5, :128] = 0.
            continuation[17, 128:256] = 0.
        elif scenario == "graded_collision_survival":
            probabilities = torch.tensor((.05, .25, .60, .90), device=device).repeat(256)
            continuation = continuation * (1. - probabilities[None, :])
        continuation.requires_grad_(True)
        next_value = torch.randn(32, 1024, device=device, requires_grad=True)
        weight = torch.randn(32, 1024, device=device)
        args = (reward, continuation, next_value, .99, .95)
        left = eager_returns(*args)
        left.backward(weight)
        eager_grads = [x.grad.detach().clone() for x in (reward, continuation, next_value)]
        reward2, continuation2, next2 = (x.detach().clone().requires_grad_(True)
                                         for x in (reward, continuation, next_value))
        right = compiled_returns(reward2, continuation2, next2, .99, .95)
        right.backward(weight)
        compiled_grads = [x.grad.detach().clone() for x in (reward2, continuation2, next2)]
        report = {
            "output": compare(left, right),
            "reward_gradient": compare(eager_grads[0], compiled_grads[0]),
            "continuation_gradient": compare(eager_grads[1], compiled_grads[1]),
            "bootstrap_gradient": compare(eager_grads[2], compiled_grads[2]),
        }
        report["passed"] = all(value["relative_l2"] <= 2e-5 and value["max_abs"] <= 2e-5
                               for value in report.values())
        returns_reports[scenario] = report
    return {"critic_loss": critic_report, "lambda_returns": returns_reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--wm-initial", type=Path, required=True)
    parser.add_argument("--wm-batch", type=Path, required=True)
    parser.add_argument("--optimization-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--wm-mode", choices=("fixed_shape_eager", "fixed_shape_compiled"),
                        default="fixed_shape_eager")
    parser.add_argument("--captured-weights", action="store_true",
                        help="Restore the original model/normalizer/optimizer from the failure capture")
    cli = parser.parse_args()
    if cli.output.exists():
        parser.error("Output already exists")
    fixture = torch.load(cli.fixture, map_location=cli.device, weights_only=False)
    initial = torch.load(cli.wm_initial, map_location=cli.device, weights_only=True)
    record = torch.load(cli.wm_batch, map_location=cli.device, weights_only=True)
    captured = record["batch"]
    checkpoint = torch.load(cli.checkpoint, map_location=cli.device, weights_only=True)
    with aligned_source(cli.reference, accelerated=True,
                        optimization_config=cli.optimization_config) as source:
        sys.path.insert(0, str(source))
        from go2w_supermimic.core import train
        from go2w_supermimic.core.terrain import TerrainField
        from go2w_supermimic.core import training_acceleration as acceleration
        from go2w_supermimic.core import imagine

        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        field = TerrainField(*initial["field"])
        args = train.parser().parse_args([
            "--terrain", "--terrain-revision", "8", "--command-curriculum",
            "--precision-optimization-config", str(source / "precision_optimization_config.json"),
            "--device", cli.device, "--num-envs", "2048", "--wm-batch", str(len(captured["state"])),
            "--wm-micro-batch", str(len(captured["state"])), "--imag-batch", "4096",
            "--imag-micro-batch", "1024", "--horizon", "32", "--wm-window", "8",
            "--execution", "queued", "--precision", "fp32", "--compile-learning", "imagination",
        ])
        order, dt = checkpoint["env_action_order"], checkpoint["dt"]
        wm_checkpoint = cli.checkpoint
        if cli.captured_weights:
            restored = copy.deepcopy(checkpoint)
            restored["world_model"] = initial["model"]
            restored["world_model"]["model"].update(record["buffers"])
            restored["optimizers"][0] = initial["optimizer"]
            wm_checkpoint = cli.output.with_suffix(".replay.pt")
            if wm_checkpoint.exists():
                raise FileExistsError(wm_checkpoint)
            torch.save(restored, wm_checkpoint)
        try:
            wm = validate_wm(train, args, field, wm_checkpoint, order, dt, captured, cli.wm_mode)
        finally:
            if cli.captured_weights:
                wm_checkpoint.unlink()
        args.wm_execution = "dynamic_eager"
        learner = train.Learner(args, field)
        learner.load(str(cli.checkpoint), order, dt)
        compiled = validate_compiled_kernels(train, acceleration, imagine, learner, fixture, cli.device)
    report = {
        "checkpoint": str(cli.checkpoint.resolve()),
        "wm_batch": str(cli.wm_batch.resolve()),
        "wm_batch_size": len(captured["state"]),
        "wm_window": int(captured["action"].shape[1]),
        "device": cli.device,
        "precision": "fp32",
        "fixed_shape_wm_mode": cli.wm_mode,
        "original_captured_weights_and_normalization": cli.captured_weights,
        "fixed_shape_wm": wm,
        "compiled_kernels": compiled,
        "passed": all(case["passed"] for case in wm.values())
                  and compiled["critic_loss"]["passed"]
                  and all(row["passed"] for row in compiled["lambda_returns"].values()),
    }
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if not report["passed"]:
        raise SystemExit("Execution-mode equivalence validation failed")


if __name__ == "__main__":
    main()
