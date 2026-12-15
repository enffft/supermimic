"""Compare one full learner update with trajectory-wise and WM-window accumulation."""

import argparse
import copy
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from reference_source import REFERENCE_SHA, aligned_source
from training_acceleration import ordered_physics, set_precision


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
    if not optimizer.state:
        empty = torch.empty(0)
        return {"steps": [], "exp_avg": empty, "exp_avg_sq": empty.clone()}
    step_counts = [float(v["step"]) for v in optimizer.state.values()]
    return {
        "steps": step_counts,
        **{k: vector(v[k] for v in optimizer.state.values()) for k in ("exp_avg", "exp_avg_sq")},
    }


def check_nonfinite_update(train, device):
    parameter = torch.nn.Parameter(torch.tensor(1., device=device))
    optimizer = torch.optim.Adam([parameter])
    assert train.update(optimizer, parameter.square(), [parameter])
    previous = parameter.detach().clone()
    old_step, old_mean, old_square = (optimizer.state[parameter][key].clone()
                                      for key in ("step", "exp_avg", "exp_avg_sq"))
    invalid_loss = parameter * float("nan")
    finite_loss_with_invalid_grad = (parameter - parameter.detach()).sqrt()
    checks = {}
    for name, loss in (("loss", invalid_loss), ("gradient", finite_loss_with_invalid_grad)):
        state = optimizer.state[parameter]
        checks[name] = (not train.update(optimizer, loss, [parameter])
                        and parameter.grad is None and torch.equal(parameter, previous)
                        and torch.equal(state["step"], old_step)
                        and torch.equal(state["exp_avg"], old_mean)
                        and torch.equal(state["exp_avg_sq"], old_square))
    return checks


def check_replay_overwrite(train, device):
    """Compare exact sampled rows after circular overwrite and archive overwrite."""
    variants = []
    for queued in (False, True):
        torch.manual_seed(7519)
        replay = train.Replay(12, 3, device, 245, terrain=True, contacts=True, courses=True, collisions=True)
        replay.queued = queued
        for t in range(20):
            row = {key: torch.zeros_like(value[0]) for key, value in replay.data.items()}
            stamp = 10 * t + torch.arange(3, device=device)
            row["state"][:, 0] = stamp
            row["action"][:, 0] = stamp + 1000
            row["next"][:, 0] = stamp + 2000
            row["valid"][:, 0] = (stamp % 7 != 0)
            row["course"][:, 0] = 1
            row["course"][:, 2] = 1
            row["pose"][:, 0] = .1
            row["collision"][:, 0] = (stamp % 7 == 0)
            row["collision_valid"].fill_(1)
            replay.add(**row)
        draws = []
        randint = torch.randint

        def sample_indices(*args, **kwargs):
            selected = randint(*args, **kwargs)
            draws.append(selected.cpu())
            return selected

        with patch.object(torch, "randint", sample_indices):
            uniform = replay.sample(128, 8)
            empty = replay.sample_world_model(32, 8, capacity=2, keep_prob=0.)
            empty_sizes = (replay.archive.size, replay.success_archive.size)
            for _ in range(3):
                prioritized = replay.sample_world_model(32, 8, capacity=2, keep_prob=1.)
        archives = [
            (archive.size, archive.cursor, archive.data)
            for archive in (replay.archive, replay.success_archive)
        ]
        variants.append((uniform, empty, prioritized, empty_sizes, archives, draws, torch.get_rng_state().clone(),
                         torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None))
    uniform, empty, prioritized, empty_sizes, archives, draws, cpu_rng, cuda_rng = variants[0]
    other_uniform, other_empty, other_prioritized, other_sizes, other_archives, other_draws, other_cpu_rng, other_cuda_rng = (
        variants[1]
    )
    state = uniform["state"][:, :, 0]
    return {
        "uniform_samples_equal": all(torch.equal(value, other_uniform[key]) for key, value in uniform.items()),
        "empty_archives_equal": empty_sizes == other_sizes == (0, 0) and all(
            torch.equal(value, other_empty[key]) for key, value in empty.items()),
        "archive_slots_and_cursors_equal": all(
            size == other_size == 1 and cursor == other_cursor
            and all(torch.equal(value, other_data[key]) for key, value in data.items())
            for (size, cursor, data), (other_size, other_cursor, other_data) in zip(archives, other_archives)),
        "sampling_indices_equal": len(draws) == len(other_draws)
        and all(torch.equal(left, right) for left, right in zip(draws, other_draws)),
        "prioritized_samples_equal": all(torch.equal(value, other_prioritized[key])
                                         for key, value in prioritized.items()),
        "chronological_windows": bool((state.diff(dim=1) == 10).all() and state.min() >= 80),
        "action_endpoint_and_reset_alignment": all(
            bool((sample["action"][:, :, 0] == sample["state"][:, :, 0] + 1000).all()
                 and (sample["next"][:, :, 0] == sample["state"][:, :, 0] + 2000).all()
                 and (sample["valid"][:, :, 0].bool() == (sample["state"][:, :, 0] % 7 != 0)).all())
            for sample in (uniform, prioritized)),
        "rng_equal": torch.equal(cpu_rng, other_cpu_rng) and (
            cuda_rng is None or torch.equal(cuda_rng, other_cuda_rng)),
    }


def validate(cli, source):
    sys.path.insert(0, str(source))
    from go2w_supermimic.core import train
    from go2w_supermimic.core.terrain import TerrainField

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    fixture = torch.load(cli.fixture, map_location=cli.device, weights_only=True)
    field = TerrainField(*fixture["field"])
    terrain_revision = "8" if cli.optimization_config else "7"
    training_args = ["--terrain", "--terrain-revision", terrain_revision,
                     "--command-curriculum", "--device", cli.device,
                     "--imag-batch", "256", "--wm-batch", "256", "--horizon", "32"]
    if cli.optimization_config:
        training_args.extend(("--precision-optimization-config",
                              str(source / "precision_optimization_config.json")))
    args = train.parser().parse_args(training_args)
    args.compile_imagination = cli.compile
    batch = fixture["wm"]
    seed = fixture["seed"]
    if cli.scale_smoke:
        return check_scale(cli, train, args, field, fixture)
    def rows(pool, size):
        count = len(pool["state"])
        if size <= count:
            return {key: value[:size] for key, value in pool.items()}
        indices = torch.randint(count, (size,), generator=torch.Generator().manual_seed(8877))
        indices = indices.to(cli.device)
        return {key: value[indices] for key, value in pool.items()}

    wm_batch = cli.wm_batch if cli.wm_batch is not None else cli.batch
    batch, seed = rows(batch, wm_batch), rows(seed, cli.batch)
    args.wm_batch, args.imag_batch = wm_batch, cli.batch
    if cli.actor_gradient_only:
        return check_actor_gradient(cli, train, args, field, fixture, source)
    if cli.stress_masks:
        # Force an uneven prefix and test both a genuine negative label and unusable labels.
        batch["valid"][::4, 2, 0] = 0
        batch["collision_valid"][::3, :, 0] = 0
        batch["next_contacts"][::5, 1, :] = float("nan")
        if cli.candidate:
            # Inputs and endpoints beyond the first terminal transition have
            # no effect, even when those Replay slots contain non-finite data.
            for key in ("action", "previous", "next", "pose", "collision"):
                batch[key][::4, 3:] = float("nan")
            batch["next"][::4, 2] = float("nan")
    if cli.zero_masks:
        batch["valid"].zero_()
        batch["collision_valid"].zero_()

    original_rollout = train.rollout
    original_accumulated = train.accumulated_actor
    original_finish = train.finish_update
    records = {}
    reference_micro = cli.micros[0] if cli.match_micro else cli.batch if cli.compile else None
    trials = [("reference", reference_micro), *[(str(micro), micro) for micro in cli.micros]]
    for trial, micro in trials:
        candidate = trial != "reference"
        args.compile_imagination = cli.compile or candidate and cli.candidate_compile_imagination
        precision = cli.candidate_precision if candidate else "fp32"
        execution = cli.candidate_execution if candidate else "reference"
        if cli.candidate:
            args.execution = execution
            args.precision = precision
            args.compile_learning = cli.candidate_compile_learning if candidate else "imagination"
            set_precision(precision, cli.device)
        if cli.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        began = perf_counter()
        args.imag_micro_batch = micro
        args.wm_micro_batch = cli.wm_micro_batch if cli.wm_micro_batch is not None else micro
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
        records[trial] = result = {"updates": {key: 0 for key in names.values()}}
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
            key = names[optimizer]
            if key != "critic":
                result[f"{key}_raw_gradient"] = vector(p.grad for p in parameters if p.grad is not None)
            success = original_finish(optimizer, parameters, element_clip)
            result["updates"][key] += int(success)
            if success and key != "critic":
                result[f"{key}_clipped_gradient"] = vector(p.grad for p in parameters if p.grad is not None)
            return success

        torch.manual_seed(5707)
        with (ordered_physics(execution, cli.device),
              patch.object(train, "rollout", record_rollout),
              patch.object(train, "accumulated_actor", record_accumulated),
              patch.object(train, "finish_update", record_finish)):
            result["wm_loss"] = learner.fit(batch)
            result["actor_loss"], result["critic_loss"] = learner.improve(
                seed, fixture["constants"], fixture["weights"], fixture["order"], fixture["dt"]
            )
            for key in ("wm_loss", "actor_loss", "critic_loss"):
                if result[key] is not None:
                    result[key] = float(result[key])
            if cli.candidate:
                with torch.no_grad():
                    rows = batch["valid"][:, 0, 0].bool()
                    if rows.any():
                        state, pose = batch["state"][rows, 0], batch["world_pose"][rows, 0]
                        context = torch.cat((batch["context"][rows, 0], field.scan(state, pose)), -1)
                        pred, delta, *_ = learner.model.forward_all(
                            state, batch["action"][rows, 0], batch["previous"][rows, 0], context,
                        )
                        result["wm_post_update_prediction"] = vector((pred, delta))
                        result["wm_post_update_state_rmse"] = (pred - batch["next"][rows, 0]).square().mean().sqrt().item()
        result["wm_metrics"] = {k: v.item() for k, v in learner.model.last_contact_metrics.items()}
        result["target_updates"] = learner.policy_updates - starting_policy_updates
        result["rng_equal_tensor"] = torch.get_rng_state()
        if cli.device.startswith("cuda"):
            result["cuda_rng_equal_tensor"] = torch.cuda.get_rng_state()
            result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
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
        print(f"{trial} micro={micro} actor={result['actor_loss']:.7f} wm={result['wm_loss']:.7f} "
              f"critic={result['critic_loss']:.7f} seconds={result['wall_seconds']:.1f}", flush=True)

    reference = records.pop("reference")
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
        comparison["fp32_tolerance_met"] = (
            all(comparison[f"{name}_{stage}_gradient"]["cosine"] >= .9999
                and comparison[f"{name}_{stage}_gradient"]["relative_l2"] <= 2e-4
                for name in ("actor", "wm") for stage in ("raw", "clipped")
                if comparison[f"{name}_{stage}_gradient"]["reference_norm"] > 0)
            and comparison["critic_targets"]["relative_l2"] <= 2e-4
        )
        comparison["passed"] = (
            update_counts_ok and result["target_updates"] == reference["target_updates"] == 1
            and result["normalizers_unchanged"]
            and all(comparison[k] for k in comparison if k.endswith("rng_equal"))
            and (not cli.zero_masks or comparison["wm_raw_gradient"]["max_abs"] == 0.)
            and (cli.candidate_precision != "fp32" or comparison["fp32_tolerance_met"])
        )
        reports[str(micro)] = comparison
        passed &= comparison["passed"]
    nonfinite = check_nonfinite_update(train, cli.device)
    overwrite = check_replay_overwrite(train, cli.device) if cli.candidate else {}
    passed &= all(nonfinite.values()) and all(overwrite.values())
    from torch._dynamo.utils import compilation_time_metrics, counters, guard_failures

    cli.output.write_text(json.dumps({
        "checkpoint": str(cli.checkpoint), "device": cli.device, "compiled": cli.compile,
        "reference_sha": REFERENCE_SHA, "precision": cli.candidate_precision,
        "candidate_execution": cli.candidate_execution, "reference_micro_batch": reference_micro,
        "candidate_compile_learning": cli.candidate_compile_learning,
        "candidate_compile_imagination": cli.candidate_compile_imagination,
        "effective_batch": cli.batch, "wm_batch": wm_batch, "wm_micro_batch_override": cli.wm_micro_batch,
        "resampled_fixture_rows": cli.batch > len(fixture["seed"]["state"]) or wm_batch > len(fixture["wm"]["state"]),
        "horizon": 32, "wm_window": 8, "nonfinite_adam_unchanged": nonfinite, "replay_overwrite": overwrite,
        "stress_masks": cli.stress_masks, "zero_masks": cli.zero_masks,
        "compiler": {"counters": {key: dict(values) for key, values in counters.items()},
                     "guard_failure_count": sum(map(len, guard_failures.values())),
                     "timing_totals_s": {key: sum(values) for key, values in compilation_time_metrics.items()}},
        "reference": {k: sorted(set(v)) if k.endswith("_steps") else v
                      for k, v in reference.items() if not isinstance(v, torch.Tensor)},
        "candidates": reports, "passed": passed,
    }, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise SystemExit("Gradient equivalence exceeded the numerical tolerance")


def check_scale(cli, train, args, field, fixture):
    """Exercise a fixed Replay workload without a simulator."""
    if cli.candidate:
        args.execution = cli.candidate_execution
        args.precision = cli.candidate_precision
        args.compile_learning = cli.candidate_compile_learning
        args.compile_imagination |= cli.candidate_compile_imagination
        set_precision(args.precision, cli.device)
    torch.manual_seed(5707)
    args.imag_batch, args.imag_micro_batch = cli.batch, cli.micros[0]
    args.wm_batch = cli.wm_batch if cli.wm_batch is not None else 2048
    args.wm_micro_batch = cli.wm_micro_batch if cli.wm_micro_batch is not None else min(args.wm_batch, 512)
    repetitions = cli.replay_iterations if cli.replay_iterations is not None else 1
    wm_updates = 4 if cli.replay_iterations is not None else 1
    learner = train.Learner(args, field)
    start = learner.load(cli.checkpoint, fixture["order"], fixture["dt"])
    initial_updates = learner.policy_updates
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

    def sync():
        if torch.device(cli.device).type == "cuda":
            torch.cuda.current_stream(cli.device).synchronize()

    batches = [sample(fixture["wm"], args.wm_batch) for _ in range(wm_updates)]
    seed = sample(fixture["seed"], args.imag_batch)
    samples = []
    with (ordered_physics(cli.candidate_execution, cli.device),
          patch.object(train, "finish_update", finish)):
        sync()
        for iteration in range(repetitions):
            for group in learner.optimizers[1].param_groups:
                group["lr"] = train.actor_learning_rate(args, start + iteration)
            began = perf_counter()
            for batch in batches:
                wm_loss = learner.fit(batch)
            sync()
            after_wm = perf_counter()
            actor_loss, critic_loss = learner.improve(
                seed, fixture["constants"], fixture["weights"], fixture["order"], fixture["dt"],
            )
            sync()
            samples.append((after_wm - began, perf_counter() - after_wm))
    timings = dict(zip(("wm_update_s", "actor_and_critic_s"), samples[0]))
    expected = [wm_updates * repetitions, repetitions, 20 * repetitions]
    passed = recorded == expected and learner.policy_updates == initial_updates + repetitions
    cli.output.write_text(json.dumps({
        "device": cli.device, "compiled": args.compile_imagination,
        "precision": cli.candidate_precision, "compile_learning": cli.candidate_compile_learning,
        "execution": cli.candidate_execution,
        "effective_actor_batch": args.imag_batch, "actor_micro_batch": args.imag_micro_batch,
        "effective_wm_batch": args.wm_batch, "wm_micro_batch": args.wm_micro_batch,
        "horizon": args.horizon, "wm_window": args.wm_window,
        "sample": "with replacement from 256 fixed real Replay windows or imagination starts",
        "first_and_steady_phase_timings_s": samples, "wm_updates_per_iteration": wm_updates,
        "actor_loss": None if actor_loss is None else float(actor_loss),
        "critic_loss": None if critic_loss is None else float(critic_loss),
        "wm_loss": None if wm_loss is None else float(wm_loss),
        "optimizer_steps": dict(zip(("wm", "actor", "critic"), recorded)),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
        if cli.device.startswith("cuda") else None,
        **timings, "passed": passed,
    }, indent=2, allow_nan=False) + "\n")
    print(args.imag_batch, args.imag_micro_batch, "passed", passed, timings, flush=True)
    if not passed:
        raise SystemExit("Scale smoke did not complete all optimizer updates")


def check_actor_gradient(cli, train, args, field, fixture, source):
    """Run exact H32 microbatch Actor backward while making every optimizer step a no-op."""
    if not cli.optimization_config:
        raise ValueError("Actor-gradient validation requires --optimization-config for revision 8")
    args.execution = cli.candidate_execution
    args.precision = cli.candidate_precision
    args.compile_learning = cli.candidate_compile_learning
    args.compile_imagination = cli.compile or cli.candidate_compile_imagination
    args.compile_lambda_returns = cli.actor_gradient_reference
    args.imag_batch, args.imag_micro_batch = cli.batch, cli.micros[0]
    args.wm_batch = cli.wm_batch if cli.wm_batch is not None else 2048
    args.wm_micro_batch = cli.wm_micro_batch if cli.wm_micro_batch is not None else args.wm_batch
    args.precision_optimization_config = str(source / "precision_optimization_config.json")
    set_precision(args.precision, cli.device)
    learner = train.Learner(args, field)
    start = learner.load(cli.checkpoint, fixture["order"], fixture["dt"])
    seed_pool = fixture["seed"]
    constants = copy.deepcopy(fixture["constants"])
    from go2w_supermimic.core.precision_optimization import load_config

    precision = load_config(args.precision_optimization_config)
    constants["precision_optimization"] = precision["rewards"]
    constants["rolling_gate_settings"] = precision["rolling_gate"]
    constants["obstacle_progress_min_speed"] = (
        1e-6 if precision["course"].get("low_speed_progress_enabled", True) else .1)
    actor_optimizer = learner.optimizers[1]
    original_actor = vector(learner.actor.parameters())
    original_actor_norm = vector(learner.actor.buffers())
    optimizer_before = optimizer_state(actor_optimizer)
    internal_counts = dict(learner.optimizer_steps)
    policy_updates = learner.policy_updates
    eager_rollout = None
    candidate_returns = getattr(learner.target, "_lambda_returns", None)
    original_target = copy.deepcopy(learner.target.state_dict())
    from go2w_supermimic.core.training_accumulation import capture_rng, restore_rng
    if cli.actor_gradient_reference:
        from go2w_supermimic.core.imagine import lambda_returns, make_imagined_step

        eager_rollout = make_imagined_step(learner.model, learner.actor, constants, fixture["weights"],
                                          fixture["order"], dt=fixture["dt"], field=field)
    batches = []
    for repeat in range(cli.gradient_repeats):
        torch.manual_seed(cli.seed + repeat)
        ids = torch.randint(len(seed_pool["state"]), (cli.batch,), device=cli.device)
        seed = {key: value[ids] for key, value in seed_pool.items()}
        replay_rng = capture_rng(cli.device) if eager_rollout is not None else None
        gradients = {}
        captured_gradients = []

        def no_step_finish(optimizer, parameters, element_clip=None):
            if optimizer is not actor_optimizer:
                raise AssertionError("Only the Actor finish_update path is expected here")
            values = [parameter.grad.detach().flatten() for parameter in parameters
                      if parameter.grad is not None]
            flat = torch.cat(values) if values else torch.empty(0, device=cli.device)
            finite = torch.isfinite(flat)
            captured_gradients.append(flat)
            gradients.update({
                "norm": float(torch.linalg.vector_norm(flat[finite]).cpu()) if finite.any() else None,
                "maximum_absolute": float(flat[finite].abs().max().cpu()) if finite.any() else None,
                "nonfinite_count": int((~finite).sum().cpu()),
                "gradient_value_count": int(flat.numel()),
                "zero_fraction": float((flat == 0).float().mean().cpu()) if flat.numel() else 1.0,
                "clipping_fraction": (float((flat.abs() > element_clip).float().mean().cpu())
                                      if flat.numel() and element_clip else 0.0),
            })
            return True

        with (ordered_physics(cli.candidate_execution, cli.device),
              patch.object(train, "finish_update", no_step_finish),
              patch.object(train, "update", lambda *_args, **_kwargs: True)):
            actor_loss, critic_loss = learner.improve(
                seed, constants, fixture["weights"], fixture["order"], fixture["dt"], update_actor=True)
        equivalence = []
        if eager_rollout is not None and captured_gradients and gradients["nonfinite_count"] == 0:
            compiled_step = learner.imagined_step
            result_stats = gradients.copy()
            actual = captured_gradients[0]
            for reference_micro in dict.fromkeys(cli.micros):
                restore_rng(replay_rng, cli.device)
                learner.target.load_state_dict(original_target)
                args.imag_micro_batch = reference_micro
                learner.imagined_step = eager_rollout
                learner.target._lambda_returns = lambda_returns
                captured_gradients.clear()
                with (ordered_physics(cli.candidate_execution, cli.device),
                      patch.object(train, "finish_update", no_step_finish),
                      patch.object(train, "update", lambda *_args, **_kwargs: True)):
                    eager_loss, _ = learner.improve(
                        seed, constants, fixture["weights"], fixture["order"], fixture["dt"], update_actor=True)
                if not captured_gradients or gradients["nonfinite_count"]:
                    equivalence.append({"reference_micro_batch": reference_micro, "passed": False})
                    continue
                reference = captured_gradients[0]
                error = torch.linalg.vector_norm(actual - reference) / torch.linalg.vector_norm(reference)
                cosine = torch.nn.functional.cosine_similarity(actual, reference, dim=0)
                loss_delta = float((actor_loss - eager_loss).abs())
                # Small rounding shifts can change which side of a piecewise terrain
                # interpolation cell or wheel reduction tie a rollout visits.
                equivalence.append({
                    "relative_l2": float(error), "cosine": float(cosine), "loss_abs": loss_delta,
                    "reference_micro_batch": reference_micro,
                    "passed": bool(error <= .005 and cosine >= .9999 and loss_delta <= .0002),
                })
            args.imag_micro_batch = cli.micros[0]
            learner.imagined_step = compiled_step
            learner.target._lambda_returns = candidate_returns
            gradients = result_stats
        batches.append({
            "eager_comparison": equivalence,
            "repeat": repeat,
            "seed": cli.seed + repeat,
            "actor_loss": None if actor_loss is None else float(actor_loss),
            "critic_loss": None if critic_loss is None else float(critic_loss),
            "gradient": gradients,
        })
        actor_optimizer.zero_grad(set_to_none=True)
        learner.target.load_state_dict(original_target)

    actor_unchanged = torch.equal(original_actor, vector(learner.actor.parameters()))
    actor_norm_unchanged = torch.equal(original_actor_norm, vector(learner.actor.buffers()))
    optimizer_after = optimizer_state(actor_optimizer)
    optimizer_unchanged = (optimizer_before["steps"] == optimizer_after["steps"]
                           and torch.equal(optimizer_before["exp_avg"], optimizer_after["exp_avg"])
                           and torch.equal(optimizer_before["exp_avg_sq"], optimizer_after["exp_avg_sq"]))
    for name, count in internal_counts.items():
        learner.optimizer_steps[name] = count
    learner.policy_updates = policy_updates
    passed = (actor_unchanged and actor_norm_unchanged and optimizer_unchanged
              and all(batch["actor_loss"] is not None
                      and torch.isfinite(torch.tensor(batch["actor_loss"]))
                      and batch["gradient"].get("norm") is not None
                      and batch["gradient"].get("norm", 0.0) > 0
                      and batch["gradient"].get("nonfinite_count") == 0
                      and (not cli.actor_gradient_reference or
                           (batch["eager_comparison"] and all(row["passed"] for row in batch["eager_comparison"])))
                      for batch in batches))
    report = {
        "checkpoint": str(cli.checkpoint.resolve()), "checkpoint_step": int(start),
        "execution": cli.candidate_execution, "precision": cli.candidate_precision,
        "compile_learning": cli.candidate_compile_learning,
        "compiled_imagination": args.compile_imagination,
        "effective_batch": cli.batch, "micro_batch": cli.micros[0], "horizon": args.horizon,
        "sample": "fixed real Replay states; sample with replacement from the stored 256-row pool",
        "actor_optimizer_step_executed": False,
        "actor_parameters_unchanged": actor_unchanged,
        "actor_normalization_unchanged": actor_norm_unchanged,
        "actor_optimizer_state_unchanged": optimizer_unchanged,
        "batches": batches, "passed": passed,
    }
    cli.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if not passed:
        raise SystemExit("H32 Actor gradient readiness check failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--optimization-config", type=Path,
                   help="Enable the revision 8 structured WM and reward contract")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--wm-batch", type=int)
    p.add_argument("--wm-micro-batch", type=int, help="Use this WM micro batch for every trial")
    p.add_argument("--micros", type=int, nargs="+", default=[128, 64, 32])
    p.add_argument("--scale-smoke", action="store_true", help="Run one full update at the requested scale")
    p.add_argument("--replay-iterations", type=int, help="Run full learner iterations on the same fixture")
    p.add_argument("--stress-masks", action="store_true")
    p.add_argument("--zero-masks", action="store_true")
    p.add_argument("--match-micro", action="store_true", help="Compare both modes at the same micro batch")
    p.add_argument("--candidate-execution", choices=("reference", "queued"), default="reference")
    p.add_argument("--candidate-precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    p.add_argument("--candidate-compile-learning", choices=("imagination", "wm", "all"), default="imagination")
    p.add_argument("--candidate-compile-imagination", action="store_true")
    p.add_argument("--actor-gradient-only", action="store_true",
                   help="Run full H32 Actor backward without calling any optimizer step")
    p.add_argument("--actor-gradient-reference", action="store_true",
                   help="Compare with eager using the last supplied micro batch size")
    p.add_argument("--gradient-repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    args.candidate = (args.candidate_execution != "reference" or args.candidate_precision != "fp32"
                      or args.candidate_compile_learning != "imagination" or args.candidate_compile_imagination)
    if (args.output.exists() or not 1 <= args.batch or args.gradient_repeats < 1
            or any(m < 1 or m > args.batch for m in args.micros)):
        p.error("Use a new output and micro batches up to the effective batch")
    if args.match_micro and len(args.micros) != 1:
        p.error("--match-micro requires one micro batch")
    if args.replay_iterations is not None:
        if args.replay_iterations < 1:
            p.error("--replay-iterations must be positive")
        args.scale_smoke = True
    if args.scale_smoke and args.match_micro:
        p.error("--match-micro applies to comparisons of two updates")
    if args.scale_smoke and len(args.micros) != 1:
        p.error("Specify one micro batch for a scale smoke")
    wm_batch = args.wm_batch if args.wm_batch is not None else (2048 if args.scale_smoke else args.batch)
    if wm_batch < 1 or args.wm_micro_batch is not None and not 1 <= args.wm_micro_batch <= wm_batch:
        p.error("WM batch and micro batch must be positive and the micro batch must fit")
    if args.optimization_config is not None and not args.optimization_config.is_file():
        p.error("--optimization-config must name an existing JSON file")
    with aligned_source(args.reference, accelerated=args.candidate,
                        optimization_config=args.optimization_config) as source:
        validate(args, source)


if __name__ == "__main__":
    main()
