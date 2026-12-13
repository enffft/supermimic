"""Compare one full learner update with trajectory-wise and WM-window accumulation."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from reference_source import aligned_source


def vector(tensors):
    return torch.cat([x.detach().cpu().flatten() for x in tensors])


def difference(reference, candidate):
    a, b = reference.double().flatten(), candidate.double().flatten()
    error = b - a
    return {
        "reference_norm": a.norm().item(), "candidate_norm": b.norm().item(),
        "relative_l2": (error.norm() / a.norm().clamp_min(1e-30)).item(),
        "max_abs": error.abs().max().item(),
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-30).item(),
    }


def optimizer_state(optimizer):
    step_counts = [float(v["step"]) for v in optimizer.state.values()]
    return {
        "steps": step_counts,
        **{k: vector(v[k] for v in optimizer.state.values()) for k in ("exp_avg", "exp_avg_sq")},
    }


def validate(cli, source):
    sys.path.insert(0, str(source))
    from go2w_supermimic.core import train
    from go2w_supermimic.core.terrain import TerrainField

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    fixture = torch.load(cli.fixture, map_location=cli.device, weights_only=True)
    field = TerrainField(*fixture["field"])
    args = train.parser().parse_args(
        ["--terrain", "--terrain-revision", "7", "--command-curriculum", "--device", cli.device,
         "--imag-batch", "256", "--wm-batch", "256", "--horizon", "32"]
    )
    args.compile_imagination = cli.compile
    batch = fixture["wm"]
    seed = fixture["seed"]
    if cli.scale_smoke:
        return check_scale(cli, train, args, field, fixture)
    if cli.batch != 256:
        batch = {k: v[:cli.batch] for k, v in batch.items()}
        seed = {k: v[:cli.batch] for k, v in seed.items()}
    if cli.stress_masks:
        # Force an uneven prefix and test both a genuine negative label and unusable labels.
        batch["valid"][::4, 2, 0] = 0
        batch["collision_valid"][::3, :, 0] = 0
        batch["next_contacts"][::5, 1, :] = float("nan")
    if cli.zero_masks:
        batch["valid"].zero_()
        batch["collision_valid"].zero_()

    original_rollout = train.rollout
    original_accumulated = train.accumulated_actor
    original_finish = train.finish_update
    records = {}
    micros = [cli.batch, *cli.micros] if cli.compile else [None, *cli.micros]
    for micro in micros:
        if cli.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        began = perf_counter()
        args.imag_micro_batch = micro
        args.wm_micro_batch = micro
        torch.manual_seed(5432)
        learner = train.Learner(args, field)
        iteration = learner.load(cli.checkpoint, fixture["order"], fixture["dt"])
        starting_policy_updates = learner.policy_updates
        for group in learner.optimizers[1].param_groups:
            group["lr"] = train.actor_learning_rate(args, iteration)
        modules = (learner.model, learner.actor, learner.critic, learner.target)
        names = dict(zip(learner.optimizers, ("wm", "actor", "critic")))
        initial = [vector(module.parameters()) for module in modules]
        normalizers = [vector(module.buffers()) for module in modules]
        records[micro] = result = {"updates": {name: 0 for name in names.values()}}
        for name, optimizer in zip(names.values(), learner.optimizers):
            result[f"{name}_starting_steps"] = optimizer_state(optimizer)["steps"]

        def record_rollout(*call_args, **call_kwargs):
            output = original_rollout(*call_args, **call_kwargs)
            if micro is None:
                result["critic_inputs"] = output[1].detach().cpu()
                result["critic_targets"] = output[2].detach().cpu()
            return output

        def record_accumulated(*call_args, **call_kwargs):
            output = original_accumulated(*call_args, **call_kwargs)
            result["critic_inputs"] = output[1].detach().cpu()
            result["critic_targets"] = output[2].detach().cpu()
            return output

        def record_finish(optimizer, parameters, element_clip=None):
            name = names[optimizer]
            result["updates"][name] += 1
            if name != "critic":
                result[f"{name}_raw_gradient"] = vector(p.grad for p in parameters if p.grad is not None)
            success = original_finish(optimizer, parameters, element_clip)
            if name != "critic":
                result[f"{name}_clipped_gradient"] = vector(p.grad for p in parameters if p.grad is not None)
            return success

        torch.manual_seed(5707)
        with (patch.object(train, "rollout", record_rollout),
              patch.object(train, "accumulated_actor", record_accumulated),
              patch.object(train, "finish_update", record_finish)):
            result["wm_loss"] = learner.fit(batch)
            result["actor_loss"], result["critic_loss"] = learner.improve(
                seed, fixture["constants"], fixture["weights"], fixture["order"], fixture["dt"]
            )
        result["wm_metrics"] = {k: v.item() for k, v in learner.model.last_contact_metrics.items()}
        result["target_updates"] = learner.policy_updates - starting_policy_updates
        result["rng_equal_tensor"] = torch.get_rng_state()
        if cli.device.startswith("cuda"):
            result["cuda_rng_equal_tensor"] = torch.cuda.get_rng_state()
            result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        result["normalizers_unchanged"] = all(torch.equal(a, vector(m.buffers()))
                                             for a, m in zip(normalizers, modules))
        for name, module, before in zip(("wm", "actor", "critic", "target"), modules, initial):
            result[f"{name}_parameters"] = vector(module.parameters())
            result[f"{name}_parameter_update"] = result[f"{name}_parameters"] - before
        for name, optimizer in zip(names.values(), learner.optimizers):
            state = optimizer_state(optimizer)
            result[f"{name}_steps"] = state["steps"]
            result[f"{name}_adam_first_moment"] = state["exp_avg"]
            result[f"{name}_adam_second_moment"] = state["exp_avg_sq"]
        result["wall_seconds"] = perf_counter() - began
        print(f"micro={micro} actor={result['actor_loss']:.7f} wm={result['wm_loss']:.7f} "
              f"critic={result['critic_loss']:.7f} seconds={result['wall_seconds']:.1f}", flush=True)

    reference = records.pop(micros[0])
    reports = {}
    passed = reference["updates"] == {"wm": 1, "actor": 1, "critic": 20}
    for micro, result in records.items():
        comparison = {}
        for key, value in result.items():
            if key.endswith("rng_equal_tensor"):
                comparison[key.removesuffix("_tensor")] = torch.equal(reference[key], value)
            elif isinstance(value, torch.Tensor):
                comparison[key] = difference(reference[key], value)
            else:
                comparison[key] = sorted(set(value)) if key.endswith("_steps") else value
        comparison["objective_absolute_errors"] = {k: abs(result[k] - reference[k])
                                                   for k in ("wm_loss", "actor_loss", "critic_loss")}
        update_counts_ok = result["updates"] == reference["updates"]
        for name in ("wm", "actor", "critic"):
            steps = result["updates"][name]
            before = result[f"{name}_starting_steps"]
            after = result[f"{name}_steps"]
            update_counts_ok &= before == reference[f"{name}_starting_steps"]
            update_counts_ok &= len(before) == len(after) and after == reference[f"{name}_steps"]
            if name == "wm" and cli.zero_masks:
                update_counts_ok &= all(new - old in (0, steps) for old, new in zip(before, after))
                update_counts_ok &= any(new - old == steps for old, new in zip(before, after))
            else:
                update_counts_ok &= all(new - old == steps for old, new in zip(before, after))
        comparison["passed"] = (
            update_counts_ok and result["target_updates"] == reference["target_updates"] == 1
            and result["normalizers_unchanged"]
            and all(comparison[k] for k in comparison if k.endswith("rng_equal"))
            and all(comparison[f"{name}_{stage}_gradient"]["cosine"] >= .9999
                    and comparison[f"{name}_{stage}_gradient"]["relative_l2"] <= 2e-4
                    for name in ("actor", "wm") for stage in ("raw", "clipped")
                    if comparison[f"{name}_{stage}_gradient"]["reference_norm"] > 0)
            and (not cli.zero_masks or comparison["wm_raw_gradient"]["max_abs"] == 0.)
            and comparison["critic_targets"]["relative_l2"] <= 2e-4
        )
        reports[str(micro)] = comparison
        passed &= comparison["passed"]
    cli.output.write_text(json.dumps({
        "checkpoint": str(cli.checkpoint), "device": cli.device, "compiled": cli.compile,
        "precision": "float32", "effective_batch": cli.batch, "horizon": 32, "wm_window": 8,
        "stress_masks": cli.stress_masks, "zero_masks": cli.zero_masks,
        "reference": {k: sorted(set(v)) if k.endswith("_steps") else v
                      for k, v in reference.items() if not isinstance(v, torch.Tensor)},
        "candidates": reports, "passed": passed,
    }, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise SystemExit("Gradient equivalence exceeded the numerical tolerance")


def check_scale(cli, train, args, field, fixture):
    """Exercise the full learner update with fixed-size sampled tensors, without a simulator."""
    torch.manual_seed(5707)
    args.imag_batch, args.imag_micro_batch = cli.batch, cli.micros[0]
    args.wm_batch, args.wm_micro_batch = 2048, 512
    learner = train.Learner(args, field)
    start = learner.load(cli.checkpoint, fixture["order"], fixture["dt"])
    initial_updates = learner.policy_updates
    for group in learner.optimizers[1].param_groups:
        group["lr"] = train.actor_learning_rate(args, start)
    recorded = [0, 0, 0]
    original_finish = train.finish_update

    def finish(optimizer, *call_args):
        ok = original_finish(optimizer, *call_args)
        recorded[learner.optimizers.index(optimizer)] += int(ok)
        return ok

    def sample(pool, count):
        # Reuse real replay rows. This exercises shapes and update counts without
        # making claims about diverse training data or simulator memory.
        ids = torch.randint(len(pool["state"]), (count,), device=cli.device)
        return {key: value[ids] for key, value in pool.items()}

    timings = {}
    with patch.object(train, "finish_update", finish):
        began = perf_counter()
        wm_loss = learner.fit(sample(fixture["wm"], args.wm_batch))
        timings["wm_update_s"] = perf_counter() - began
        began = perf_counter()
        actor_loss, critic_loss = learner.improve(
            sample(fixture["seed"], args.imag_batch), fixture["constants"], fixture["weights"],
            fixture["order"], fixture["dt"],
        )
        timings["actor_and_critic_s"] = perf_counter() - began
    passed = recorded == [1, 1, 20] and learner.policy_updates == initial_updates + 1
    cli.output.write_text(json.dumps({
        "device": cli.device, "compiled": cli.compile, "precision": "float32",
        "effective_actor_batch": args.imag_batch, "actor_micro_batch": args.imag_micro_batch,
        "effective_wm_batch": args.wm_batch, "wm_micro_batch": args.wm_micro_batch,
        "horizon": args.horizon, "wm_window": args.wm_window,
        "sample": "with replacement from 256 fixed real Replay windows or imagination starts",
        "actor_loss": actor_loss, "critic_loss": critic_loss, "wm_loss": wm_loss,
        "optimizer_steps": dict(zip(("wm", "actor", "critic"), recorded)),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
        if cli.device.startswith("cuda") else None,
        **timings, "passed": passed,
    }, indent=2, allow_nan=False) + "\n")
    print(args.imag_batch, args.imag_micro_batch, "passed", passed, timings, flush=True)
    if not passed:
        raise SystemExit("Scale smoke did not complete all optimizer updates")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--micros", type=int, nargs="+", default=[128, 64, 32])
    p.add_argument("--scale-smoke", action="store_true", help="Run one full update at the requested scale")
    p.add_argument("--stress-masks", action="store_true")
    p.add_argument("--zero-masks", action="store_true")
    args = p.parse_args()
    if args.output.exists() or not 1 <= args.batch or any(m < 1 or m >= args.batch for m in args.micros):
        p.error("Use a new output and micro batches smaller than the effective batch")
    if args.scale_smoke and len(args.micros) != 1:
        p.error("Specify one micro batch for a scale smoke")
    if not args.scale_smoke and args.batch > 256:
        p.error("Equivalence uses at most 256 rows from the fixed Replay fixture")
    with aligned_source(args.reference) as source:
        validate(args, source)


if __name__ == "__main__":
    main()
